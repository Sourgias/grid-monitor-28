r"""
111_cost_both_sides.py  -  which model is cheapest when one kind of mistake costs more than the other?
------------------------------------------------------------------------------------------------------
Needs   : results\108_predictions.csv.gz (108), prepared hourly table (31) for the surplus
Writes  : results\111_costs.csv, results\111_compare.csv

THE TWO SIDES
  too LOW  : more net load came than we forecast (we are short: fear of the grid operator or a supplier)
  too HIGH : less net load came than we forecast (we are long: fear of someone who bought too much)
  Cost of an hour = (weight low) x MW too low + (weight high) x MW too high. Weights low:high tried:
  3:1, 2:1, 1:1 (= MAE), 1:2, 1:3. THE WEIGHTS ARE ASSUMPTIONS, not Greek imbalance prices. Costs are points,
  not euros, and columns with different weights must not be compared with each other.

WHAT IT DOES (no model is trained)
  Plain    : each saved forecast as it is.
  Adjusted : the forecast + the quantile low / (low + high) of its own errors over the last 180 days (D-2 and
             older), separately for surplus / no-surplus and day (9-17h) / other hours; no change with fewer
             than 30 past hours. 180 days and the groups were fixed before running and are not tuned.
  Validation starts in July 2024, so that past errors exist.

Run:  python 111_cost_both_sides.py            (about a minute)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
PERIODS = [("validation", ("2024-07-01", "2025-12-31")), ("test 2026", ("2026-01-01", "2026-10-31")),
           ("fresh", ("2026-11-01", "2026-12-08"))]
WEIGHTS = [(3, 1), (2, 1), (1, 1), (1, 2), (1, 3)]
DAYS, MIN_HOURS = 180, 30
M1, M2 = "Model 1 (C2)", "Model 2 (L5 + C2)"
NAMES = {"tuned C2 [Model 1]": M1, "L5 + C2 [Model 2]": M2, "88": "88", "L5 + 88": "L5 + 88", "104": "104"}


def cost(f, y, w):
    e = y - f
    return w[0] * e.clip(lower=0) + w[1] * (-e).clip(lower=0)


def adjusted(f, y, group, taus):
    """f + past error quantiles; one column per tau."""
    e = y - f
    out = {t: np.zeros(len(f)) for t in taus}
    day = f.index.normalize()
    for d in day.unique():
        now = np.flatnonzero(day == d)
        w = (day < d - pd.Timedelta(days=1)) & (day >= d - pd.Timedelta(days=DAYS + 1))
        ew, gw = e.to_numpy()[w], group[w]
        for g in np.unique(group[now]):
            z = ew[gw == g]
            if len(z) >= MIN_HOURS:
                for t, q in zip(taus, np.quantile(z, taus)):
                    out[t][now[group[now] == g]] = q
    return {t: f + v for t, v in out.items()}


def boot(a, b, rng, n=2000):
    d = (a - b).groupby(a.index.normalize()).agg(["sum", "size"]).to_numpy()
    i = rng.integers(0, len(d), (n, len(d)))
    r = d[i, 0].sum(1) / d[i, 1].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return (a - b).mean(), lo, hi, "clearly CHEAPER" if hi < 0 else "clearly DEARER" if lo > 0 else "not clear"


def main():
    pd.set_option("display.width", 220)
    P = m36.read(RESULTS / "108_predictions.csv.gz")
    y = P.pop("actual")
    P = P.rename(columns=NAMES)
    h = m36.read(m36.HOURLY_FILE)
    s = (h["res_fc"] - h["load_fc"]).reindex(P.index)
    group = ((s > 0).astype(int) * 2 + ((P.index.hour >= 9) & (P.index.hour <= 17)).astype(int)).to_numpy()
    taus = [w[0] / sum(w) for w in WEIGHTS]
    adj = {k: adjusted(P[k], y, group, taus) for k in P}
    F = {(k, "plain", w): P[k] for k in P for w in WEIGHTS}
    F |= {(k, "adjusted", w): adj[k][t] for k in P for w, t in zip(WEIGHTS, taus)}
    rows = []
    for (k, how, w), f in F.items():
        for hours, q in [("all", s > -1e9), ("surplus", s > 0)]:
            for pn, p in PERIODS:
                rows.append({"hours": hours, "period": pn, "model": k, "forecast": how, "low:high": f"{w[0]}:{w[1]}",
                             "cost": in_period(cost(f, y, w)[q], p).mean()})
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "111_costs.csv", index=False)
    order = [f"{a}:{b}" for a, b in WEIGHTS]
    for hours in ["all", "surplus"]:
        for pn, _ in PERIODS:
            t = T[(T.hours == hours) & (T.period == pn)].pivot(index=["forecast", "model"], columns="low:high", values="cost")[order]
            print(f"\nCost per hour (points), {hours} hours, {pn}. Weights = too low : too high")
            print(t.sort_index(ascending=[False, True]).round(0).astype(int).to_string())
            print("   cheapest:", {c: " ".join(t[c].idxmin()) for c in order})
    rng = np.random.default_rng(111)
    rows = []
    for w in WEIGHTS:
        for a, b in [((M2, "plain"), (M1, "plain")), ((M2, "adjusted"), (M2, "plain")), ((M2, "adjusted"), (M1, "adjusted"))]:
            for hours, q in [("all", s > -1e9), ("surplus", s > 0)]:
                for pn, p in PERIODS:
                    d = boot(in_period(cost(F[(*a, w)], y, w)[q], p), in_period(cost(F[(*b, w)], y, w)[q], p), rng)
                    rows.append({"low:high": f"{w[0]}:{w[1]}", "first": " ".join(a), "minus": " ".join(b), "hours": hours,
                                 "period": pn, "diff": d[0], "ci_lo": d[1], "ci_hi": d[2], "verdict": d[3]})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "111_compare.csv", index=False)
    print("\nDifferences in cost, 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))
    print("\nSaved results\\111_*")


if __name__ == "__main__":
    main()
