r"""
115_curtailment_flag.py  -  is ADMIE's miss on surplus hours really about curtailment? ADMIE's own flag says when
-----------------------------------------------------------------------------------------------------------------
Needs   : data\imbalance\prepared\imbalance_hourly.csv.gz (113), results\108_predictions.csv.gz,
          results\71_predictions.csv.gz, hourly table (31)
Writes  : results\115_by_flag.csv, results\115_compare.csv

WHY
  Until now curtailment was our guess for the low misses on deep surplus. ADMIE's settlement files carry Curt_Flag
  per quarter from 18 July 2025. We read it as "curtailment orders were given in this quarter" (see 113). It is
  yes or no, it does not say how many MW.

WHAT IT DOES (description only)
  Hours from 19 July 2025 to 8 December 2026. Curtailed = flag on in at least 3 of 4 quarters; not = in none.
  For each size of ADMIE's forecast surplus: share of hours curtailed, and bias and MAE of ADMIE, Model 1 and
  Model 2 with and without the flag. The difference curtailed - not, 95% day-block bootstrap.
  Table 3 (added after the first run): surplus above 1,500 MW, split by the flag AND by a day-ahead price at or
  below zero, to 31 Oct 2026. Renewables may also stay off because nobody pays for them, with no order from ADMIE.
  The flag is known only afterwards, so it can explain an error but it can NOT be an input.

HOW TO READ IT (written before running)
  Curtailment explains it  : at the same surplus, ADMIE's bias is much lower (more negative) with the flag.
  It does not              : the bias is about the same with and without the flag.

Run:  python 115_curtailment_flag.py            (a few seconds)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
EDGES, LABELS = [-1e9, -1000, 0, 500, 1500, 3000, 1e9], ["below -1000", "-1000-0", "0-500", "500-1500", "1500-3000", "> 3000"]


def boot_diff(e, f, rng, n=3000):
    """mean of e on flagged minus not flagged hours, whole days resampled."""
    d = pd.DataFrame({"a": e.where(f), "b": e.where(~f)}).groupby(e.index.normalize()).agg(["sum", "count"]).to_numpy()
    i = rng.integers(0, len(d), (n, len(d)))
    s = d[i].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    return e[f].mean() - e[~f].mean(), *np.nanpercentile(r, [2.5, 97.5])


def main():
    pd.set_option("display.width", 220)
    P = m36.read(RESULTS / "108_predictions.csv.gz")
    h = m36.read(m36.HOURLY_FILE)
    curt = m36.read(PROJECT_DIR / "data" / "imbalance" / "prepared" / "imbalance_hourly.csv.gz")["curt"].reindex(P.index)
    D = pd.DataFrame({"ADMIE": m36.read(RESULTS / "71_predictions.csv.gz")["ADMIE published"].reindex(P.index) - P["actual"],
                      "Model 1": P["tuned C2 [Model 1]"] - P["actual"], "Model 2": P["L5 + C2 [Model 2]"] - P["actual"],
                      "res": (h["res_fc"] - h["res_scada"]).reindex(P.index), "s": (h["res_fc"] - h["load_fc"]).reindex(P.index),
                      "curt": curt})
    D = D[(D.index >= "2025-07-19") & D.curt.notna() & ((D.curt >= 0.75) | (D.curt == 0))]
    f = D.curt >= 0.75
    band = pd.cut(D.s, EDGES, labels=LABELS)
    print(f"Hours: {len(D)}, curtailed: {int(f.sum())} ({100 * f.mean():.1f}%)")
    rows, comp = [], []
    for b in ["all"] + LABELS:
        q = pd.Series(True, D.index) if b == "all" else band == b
        for name, k in [("curtailed", q & f), ("not", q & ~f)]:
            if k.sum() >= 24:
                rows.append({"surplus": b, "hours are": name, "n": int(k.sum()), "% of the band": 100 * k.sum() / q.sum(), "mean surplus": D.s[k].mean(),
                             **{f"bias {m}": D[m][k].mean() for m in ("ADMIE", "Model 1", "Model 2")},
                             **{f"MAE {m}": D[m][k].abs().mean() for m in ("ADMIE", "Model 1", "Model 2")},
                             "renewables forecast - measured": D["res"][k].mean()})
        if min((q & f).sum(), (q & ~f).sum()) >= 24:
            for m in ("ADMIE", "Model 1", "Model 2"):
                d, lo, hi = boot_diff(D[m][q], f[q], np.random.default_rng(115))
                comp.append({"surplus": b, "forecast": m, "bias curtailed - not": d, "ci_lo": lo, "ci_hi": hi,
                             "clear": "yes" if lo > 0 or hi < 0 else "no"})
    T, C = pd.DataFrame(rows), pd.DataFrame(comp)
    T.to_csv(RESULTS / "115_by_flag.csv", index=False)
    C.to_csv(RESULTS / "115_compare.csv", index=False)
    print("\n1. By size of ADMIE's forecast surplus (MW; bias = forecast - measured net load):")
    print(T.round(0).to_string(index=False))
    print("\n2. Difference in bias, curtailed minus not, 95% day-block bootstrap:")
    print(C.round(0).to_string(index=False))
    p = pd.read_csv(PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz")
    p = p.set_index(pd.to_datetime(p["date"]) + pd.to_timedelta(p["hour"], unit="h"))["price"]
    D["price"] = p[~p.index.duplicated()].reindex(D.index)
    x = D[(D.s > 1500) & D.price.notna()]
    g = x.groupby([np.where(x.curt >= 0.75, "curtailed", "not"), np.where(x.price <= 0, "price <= 0", "price > 0")])
    Z = g.agg(n=("s", "size"), surplus=("s", "mean"), bias_ADMIE=("ADMIE", "mean"), bias_Model_1=("Model 1", "mean"),
              bias_Model_2=("Model 2", "mean"), renewables_gap=("res", "mean"), price=("price", "mean")).reset_index(names=["orders", "day-ahead price"])
    Z.to_csv(RESULTS / "115_by_price.csv", index=False)
    print("\n3. Surplus above 1,500 MW, by curtailment orders and day-ahead price:")
    print(Z.round(0).to_string(index=False))
    print("\nSaved results\\115_*")


if __name__ == "__main__":
    main()
