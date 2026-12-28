r"""
116_price_driven_cuts.py  -  does ADMIE miss more when the day-ahead price is zero or below, at the same surplus?
-----------------------------------------------------------------------------------------------------------------
Needs   : results\108_predictions.csv.gz, results\71_predictions.csv.gz, hourly table (31), day-ahead prices (55),
          imbalance_hourly.csv.gz (113)
Writes  : results\116_by_price.csv, results\116_adjusted.csv

WHY
  115: curtailment orders do not explain ADMIE's miss on deep surplus. Hirth (2026, preprint) shows that German wind
  and solar cut output at negative prices without any order. If Greek producers do the same, ADMIE's renewables
  forecast is too high exactly when the price is zero or below.

WHAT IT DOES (description only)
  1. ADMIE's bias and its renewables miss by surplus size, with a price <= 0 and > 0.
  2. Within a band, hours with price <= 0 still have a bigger surplus. So: a regression on surplus hours with 250 MW
     steps of surplus, hour of day and month held fixed; what is left is the effect of price <= 0 and of an order.
  95% day-block bootstrap.

HOW TO READ IT (written before running)
  Price-driven cuts fit : renewables miss clearly higher at price <= 0 for the same surplus, also with NO order.
  They do not           : no clear difference.
  It cannot PROVE a cut: price and measured renewables come out of the same day.
  The price is published around 13:00, after our 12:00 cut-off: it can explain, it can NOT be an input.

Run:  python 116_price_driven_cuts.py            (under a minute)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
EDGES, LABELS = [0, 500, 1500, 3000, 1e9], ["0-500", "500-1500", "1500-3000", "> 3000"]


def day_ahead():
    p = pd.read_csv(PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz")
    p = p.set_index(pd.to_datetime(p["date"]) + pd.to_timedelta(p["hour"], unit="h"))["price"]
    return p[~p.index.duplicated()]


def adjusted(d, target, cols, seed=116, n=1000):
    """least squares with fixed surplus steps, hours and months; returns the effect of each col with a day-block interval"""
    fixed = pd.get_dummies(pd.DataFrame({"s": (d.s.clip(upper=6000) // 250).astype(int), "h": d.index.hour,
                                         "m": d.index.to_period("M").astype(str)}, index=d.index), columns=["s", "h", "m"], drop_first=True)
    X = np.column_stack([d[cols].to_numpy(float), np.ones(len(d)), fixed.to_numpy(float)])
    y = d[target].to_numpy()
    day = pd.factorize(d.index.normalize())[0]
    k = day.max() + 1
    A, b = np.zeros((k, X.shape[1], X.shape[1])), np.zeros((k, X.shape[1]))
    for i in range(k):
        q = day == i
        A[i], b[i] = X[q].T @ X[q], X[q].T @ y[q]
    solve = lambda w: np.linalg.lstsq(np.tensordot(w, A, 1), w @ b, rcond=None)[0][:len(cols)]
    rng = np.random.default_rng(seed)
    B = np.array([solve(np.bincount(rng.integers(0, k, k), minlength=k).astype(float)) for _ in range(n)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return [{"effect of": c, "MW": e, "ci_lo": l, "ci_hi": u, "clear": "yes" if l > 0 or u < 0 else "no"}
            for c, e, l, u in zip(cols, solve(np.ones(k)), lo, hi)]


def main():
    pd.set_option("display.width", 200)
    P = m36.read(RESULTS / "108_predictions.csv.gz")
    h = m36.read(m36.HOURLY_FILE)
    D = pd.DataFrame({"bias": m36.read(RESULTS / "71_predictions.csv.gz")["ADMIE published"].reindex(P.index) - P["actual"],
                      "renewables miss": (h["res_fc"] - h["res_scada"]).reindex(P.index),
                      "s": (h["res_fc"] - h["load_fc"]).reindex(P.index), "price": day_ahead().reindex(P.index),
                      "curt": m36.read(PROJECT_DIR / "data" / "imbalance" / "prepared" / "imbalance_hourly.csv.gz")["curt"].reindex(P.index)})
    D = D[(D.s > 0) & D[["bias", "renewables miss", "price"]].notna().all(axis=1)]
    D["price <= 0"] = (D.price <= 0).astype(float)
    D["order"] = (D.curt > 0).astype(float).where(D.curt.notna())
    print(f"Surplus hours with a price: {len(D)}; price <= 0 in {int(D['price <= 0'].sum())}")
    t = D.groupby([pd.cut(D.s, EDGES, labels=LABELS), np.where(D.price <= 0, "<= 0", "> 0")], observed=True).agg(
        n=("s", "size"), surplus=("s", "mean"), bias=("bias", "mean"), renewables_miss=("renewables miss", "mean")).reset_index(names=["band", "price"])
    t.to_csv(RESULTS / "116_by_price.csv", index=False)
    print("\n1. By surplus size and price (MW):\n" + t.round(0).to_string(index=False))
    F = D[D.order.notna()]
    rows = []
    for name, d, cols in [("all surplus hours", D, ["price <= 0"]), ("Apr 2024 - 17 Jul 2025", D[D.index < "2025-07-18"], ["price <= 0"]),
                          ("from 18 Jul 2025", F, ["price <= 0", "order"]), ("from 18 Jul 2025, no order", F[F.order == 0], ["price <= 0"]),
                          ("surplus > 1500", D[D.s > 1500], ["price <= 0"])]:
        for target in ("bias", "renewables miss"):
            rows += [{"hours": name, "n": len(d), "target": target, **r} for r in adjusted(d, target, cols)]
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "116_adjusted.csv", index=False)
    print("\n2. Same surplus size, hour and month: change with a price <= 0 / with an order (MW)\n" + R.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
