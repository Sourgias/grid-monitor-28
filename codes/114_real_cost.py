r"""
114_real_cost.py  -  what do the forecast errors cost at real Greek prices?
---------------------------------------------------------------------------
Needs   : data\imbalance\prepared\imbalance_hourly.csv.gz (113), data\prices\prepared\prices_hourly.csv.gz (55),
          results\108_predictions.csv.gz (108), results\71_predictions.csv.gz (ADMIE), hourly table (31)
Writes  : results\114_spread.csv, results\114_cost.csv, results\114_compare.csv

THE BUYER  Buys on the day-ahead market 1% of the net load that a forecast says, and settles the difference to 1%
  of the real net load at ADMIE's imbalance price (one price for both directions).
    extra cost = (real - forecast) x (imbalance price - day-ahead price)
  0 = a perfect forecast. It can be NEGATIVE: with one price, a mistake that helps the system earns money.
  Assumptions: the buyer is small and does not move prices; the buyer's needs move like the whole system's; no
  fees, no uplift accounts, no intraday trading. So this compares forecasts, it is not a business case.

RULES, SET BEFORE RUNNING
  Main question: Model 2 minus Model 1, all hours and surplus hours, validation and test, 95% day-block bootstrap.
  Day-ahead prices end on 31 Oct 2026, so the new data (Nov-Dec) cannot be scored.
  Robustness: the same with the price difference cut at its 1st and 99th percentile (a few extreme hours).

ADDED AFTER THE FIRST RUN (so it explains, it does not decide)
  On 18 July 2025 the price rule changed: quarters with curtailment orders are now priced as if the system had too
  much power. Validation holds both rules, so the tables also show validation before and after that day.

ALSO  Which direction costs more on average? If the imbalance price is below the day-ahead price, having bought
  too much is the expensive mistake; if it is above, having bought too little.

Run:  python 114_real_cost.py            (a few seconds)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
PERIODS = [("validation", ("2024-04-01", "2025-12-31")), ("of which 2025", ("2025-01-01", "2025-12-31")),
           ("val. old price rule", ("2024-04-01", "2025-07-17")), ("val. new price rule", ("2025-07-18", "2025-12-31")),
           ("test 2026", ("2026-01-01", "2026-10-31"))]
SHARE = 0.01
M1, M2 = "Model 1", "Model 2"


def boot(d, rng, n=4000):
    g = d.groupby(d.index.normalize()).agg(["sum", "size"]).to_numpy()
    i = rng.integers(0, len(g), (n, len(g)))
    r = g[i, 0].sum(1) / g[i, 1].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return d.mean(), lo, hi


def main():
    pd.set_option("display.width", 220)
    P = m36.read(RESULTS / "108_predictions.csv.gz")
    y = P["actual"]
    F = {"ADMIE": m36.read(RESULTS / "71_predictions.csv.gz")["ADMIE published"].reindex(P.index),
         M1: P["tuned C2 [Model 1]"], M2: P["L5 + C2 [Model 2]"], "88": P["88"], "L5 + 88": P["L5 + 88"], "104": P["104"]}
    imb = m36.read(PROJECT_DIR / "data" / "imbalance" / "prepared" / "imbalance_hourly.csv.gz")["imb_price"]
    p = pd.read_csv(PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz")
    p = p.set_index(pd.to_datetime(p["date"]) + pd.to_timedelta(p["hour"], unit="h"))["price"]
    p = p[~p.index.duplicated()]
    h = m36.read(m36.HOURLY_FILE)
    D = pd.DataFrame({"spread": imb.reindex(P.index) - p.reindex(P.index), "da": p.reindex(P.index),
                      "s": (h["res_fc"] - h["load_fc"]).reindex(P.index)}).dropna()
    print(f"Hours with both prices: {len(D)} of {len(P)}")
    cut = D["spread"].clip(*D["spread"].quantile([0.01, 0.99]))
    kinds = {"all": D.s > -1e9, "no surplus": D.s <= 0, "surplus": D.s > 0}

    rows = []
    for pn, per in PERIODS:
        for kn, q in kinds.items():
            x = in_period(D[q], per)
            m, lo, hi = boot(x["spread"], np.random.default_rng(1))
            rows.append({"period": pn, "hours": kn, "n": len(x), "day-ahead price": x.da.mean(), "imbalance - day-ahead": m,
                         "ci_lo": lo, "ci_hi": hi, "median": x.spread.median(), "% hours below day-ahead": 100 * (x.spread < 0).mean()})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "114_spread.csv", index=False)
    print("\n1. Imbalance price minus day-ahead price (EUR/MWh). Below 0: having bought too much costs, too little earns")
    print(S.round(1).to_string(index=False))

    cost = {k: SHARE * (y - f).reindex(D.index) * D["spread"] for k, f in F.items()}
    cost_cut = {k: SHARE * (y - f).reindex(D.index) * cut for k, f in F.items()}
    rows = []
    for pn, per in PERIODS:
        for kn, q in kinds.items():
            for k in F:
                x, e = in_period(cost[k][q], per), in_period((y - F[k]).reindex(D.index)[q], per)
                m, lo, hi = boot(x, np.random.default_rng(2))
                rows.append({"period": pn, "hours": kn, "forecast": k, "MAE": e.abs().mean(), "EUR per hour": m, "ci_lo": lo,
                             "ci_hi": hi, "extremes cut": in_period(cost_cut[k][q], per).mean(), "EUR in the period": x.sum()})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "114_cost.csv", index=False)
    print("\n2. Extra cost against a perfect forecast, 1% of the system (EUR per hour; negative = the errors earned money):")
    print(C.round(1).to_string(index=False))

    rows = []
    for a, b in [(M2, M1), (M1, "ADMIE"), (M2, "ADMIE")]:
        for pn, per in PERIODS:
            for kn, q in kinds.items():
                for how, cc in [("all prices", cost), ("extremes cut", cost_cut)]:
                    m, lo, hi = boot(in_period((cc[a] - cc[b])[q], per), np.random.default_rng(3))
                    rows.append({"difference": f"{a} - {b}", "period": pn, "hours": kn, "prices": how, "EUR per hour": m, "ci_lo": lo,
                                 "ci_hi": hi, "verdict": "clearly CHEAPER" if hi < 0 else "clearly DEARER" if lo > 0 else "not clear"})
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "114_compare.csv", index=False)
    print("\n3. Differences in cost (EUR per hour, 1% of the system), 95% day-block bootstrap:")
    print(R.round(1).to_string(index=False))
    print("\nSaved results\\114_*")


if __name__ == "__main__":
    main()
