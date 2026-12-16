r"""
69_combine_c2_own.py  -  combine C2 with the one forecast that does not start from ADMIE
------------------------------------------------------------------------------------------------------
Needs   : results\53_predictions.csv.gz (53, run with --fresh-end so it reaches December 2026),
          results\50_predictions.csv.gz (50, only for a comparison), and what 50 needs (features, weather incl. Nov-Dec 2026)
Writes  : results\69_corr.csv, results\69_validation.csv, results\69_test.csv, results\69_fresh.csv,
          results\69_compare.csv, results\69_weights.csv, results\69_predictions.csv.gz

WHY (Wang, Hyndman, Li & Kang 2023, Forecast combinations: an over 50-year review, IJF 39(4))
  A combination helps when its members are accurate AND diverse (low error correlation).
  Every partner we combined with C2 so far starts from ADMIE's forecast (similar days, C0-C4, ADMIE minus
  its offset in 60 and 61): their hourly errors correlate 0.78-0.90 with C2's. The forecast built
  WITHOUT ADMIE (50, "V2 rich | trees") is much less correlated, and an hour-by-hour blend of it with
  the older correction of 49 was clearly better (52: -7.9 MW). It was never combined with C2.
  The review also says estimated weights often lose to simple ones (the "combination puzzle"), so the
  candidates go from no estimation at all to 24 weights, plus one shrunk toward a single weight.

THE CANDIDATES (forecast = w * C2 + (1 - w) * own; w chosen ONLY on the months before each month)
  B0 Bates-Granger : one weight, w = (1/MAE_C2) / (1/MAE_C2 + 1/MAE_own) on all earlier months
  B1 one weight    : the w in 0, 0.05, ..., 1 with the lowest MAE on all earlier months
  B2 hourly        : 24 weights, one per hour of day, chosen as B1 hour by hour (= 52 with C2)
  B3 shrunk        : (B2 + B1) / 2 for every hour (shrinkage toward one weight, as in the review)
  The first three months (Apr-Jun 2024) only build history.

RULES, SET BEFORE RUNNING (not changed after seeing results)
  VALIDATION = July 2024 - December 2025: the only period used to pick a candidate.
  TEST       = January - October 2026 (already seen in 53-66, so not blind).
  FRESH      = 1 November - 8 December 2026: scored only, nothing is chosen on it.
  The best candidate on VALIDATION replaces C2 only if it is better there by more than 2 MW AND the
  day-block bootstrap of 36 says "clearly BETTER". TEST and FRESH are reported for every candidate.

Run:  python 69_combine_c2_own.py --fresh-end 2026-12-08      (a few minutes: 50's model is refit
                                                               month by month, Apr 2024 - Dec 2026)
      python 69_combine_c2_own.py                              (validation and test only)
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

warnings.filterwarnings("ignore")

RESULTS = PROJECT_DIR / "results"
HISTORY_START = "2024-04-01"
VALIDATION = ("2024-07-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
TOL_MW = 2.0
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
C2_COL = "C2 + curtailment + weather"
OWN_COL = "V2 rich | trees"                 # the variant blended in 52

m36 = load_script("36_admie_error_model.py")


# ------------------------------------------------------------------ the own forecast, refit with today's code
def own_forecast(last_day):
    """50's V2 trees, walk-forward month by month from April 2024 to the last month, with the current
    code and data. The saved 50_predictions were made with an earlier version of the inputs (they differ
    by ~120 MW per hour from a refit in every month), so mixing saved months with refit months would
    not be one forecast. Everything is refit here instead."""
    m50 = load_script("50_own_forecast.py")
    m50.WF_START = HISTORY_START
    m50.WF_END = pd.Timestamp(last_day).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    y, adm, F, A, W, P = m50.m36.build_features()
    V1, V2 = m50.build(y, F, P)
    t0 = time.time()
    g = m50.wf(V2, y, m50.hgb_big, False)
    print(f"  refit of 50 ({m50.WF_START[:7]} -> {m50.WF_END[:7]}): {time.time() - t0:.0f} s")
    return g


# ------------------------------------------------------------------ weights from earlier months only
def best_w(c2, own, y):
    e = [(w * c2 + (1 - w) * own - y).abs().mean() for w in GRID]
    return float(GRID[int(np.nanargmin(e))])


def weights(D, months):
    """D: c2, own, y (hourly). For every month, the weights of B0-B3 from the months before it."""
    rows = []
    for m in months:
        past = D[(D.index >= pd.Timestamp(HISTORY_START)) & (D.index < m)]
        mae_c2, mae_own = (past.c2 - past.y).abs().mean(), (past.own - past.y).abs().mean()
        b0 = (1 / mae_c2) / (1 / mae_c2 + 1 / mae_own)
        b1 = best_w(past.c2, past.own, past.y)
        for h in range(24):
            p = past[past.index.hour == h]
            b2 = best_w(p.c2, p.own, p.y)
            rows.append({"month": m, "hour": h, "B0": b0, "B1": b1, "B2": b2, "B3": (b1 + b2) / 2})
    return pd.DataFrame(rows)


def apply(D, Wt):
    key = pd.DataFrame({"month": D.index.to_period("M").to_timestamp(), "hour": D.index.hour}, index=D.index)
    w = key.merge(Wt, on=["month", "hour"], how="left").set_index(D.index)
    return {f"{b}": w[b] * D.c2 + (1 - w[b]) * D.own for b in ["B0", "B1", "B2", "B3"]}


def table(P, y, period):
    rows = {}
    for k in P:
        e = (in_period(P[k], period) - in_period(y, period)).dropna()
        rows[k] = {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "Bias": e.mean(), "hours": len(e)}
    return pd.DataFrame(rows).T


NAMES = {"B0": "B0 Bates-Granger, one weight", "B1": "B1 one weight (grid)",
         "B2": "B2 hourly weights (24)", "B3": "B3 hourly, shrunk to one weight"}


def main():
    ap = argparse.ArgumentParser(description="C2 combined with the forecast built without ADMIE (50).")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    rng = np.random.default_rng(42)

    p53 = m36.read(RESULTS / "53_predictions.csv.gz")
    p50 = m36.read(RESULTS / "50_predictions.csv.gz")
    own = own_forecast(fresh[1] if fresh else TEST[1])
    both = pd.concat({"saved": p50[OWN_COL], "refit": own}, axis=1).dropna()
    print(f"  for the record: refit vs saved 50 (Apr 2024 - Oct 2026), mean |difference| = "
          f"{(both.saved - both.refit).abs().mean():.1f} MW; MAE saved {(both.saved - p53['actual'].reindex(both.index)).abs().mean():.1f}, "
          f"refit {(both.refit - p53['actual'].reindex(both.index)).abs().mean():.1f}")
    last = pd.Timestamp(fresh[1]) + pd.Timedelta(hours=23) if fresh else pd.Timestamp(TEST[1]) + pd.Timedelta(hours=23)
    D = pd.DataFrame({"c2": p53[C2_COL], "own": own, "y": p53["actual"]})
    D = D[(D.index >= pd.Timestamp(HISTORY_START)) & (D.index <= last)].dropna()

    # 1. how different are the errors?
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh)] if fresh else [])
    rows = []
    for name, p in periods:
        x = in_period(D, p)
        rows.append({"period": name, "corr(C2, own)": np.corrcoef(x.c2 - x.y, x.own - x.y)[0, 1],
                     "MAE C2": (x.c2 - x.y).abs().mean(), "MAE own": (x.own - x.y).abs().mean()})
    corr = pd.DataFrame(rows)
    corr.to_csv(RESULTS / "69_corr.csv", index=False)
    print("\n1. Error correlation of C2 with the forecast without ADMIE (hourly):")
    print(corr.round(2).to_string(index=False))

    # 2. weights, month by month, from earlier months only
    months = pd.date_range(VALIDATION[0], last, freq="MS")
    Wt = weights(D, months)
    Wt.to_csv(RESULTS / "69_weights.csv", index=False)
    B = apply(D, Wt)
    P = pd.DataFrame({"C2": D.c2, "Own (no ADMIE)": D.own, **{NAMES[k]: v for k, v in B.items()}})
    P.assign(actual=D.y).to_csv(RESULTS / "69_predictions.csv.gz", compression="gzip")
    w_last = Wt[Wt.month == Wt.month.max()]
    print(f"\n2. Weights on C2 for the last month ({w_last.month.iloc[0]:%Y-%m}): B0 {w_last.B0.iloc[0]:.2f}, "
          f"B1 {w_last.B1.iloc[0]:.2f}, B2 by hour {w_last.B2.min():.2f}-{w_last.B2.max():.2f}")

    # 3. scores
    pd.set_option("display.width", 200)
    for name, p in periods:
        t = table(P, D.y, p)
        t.to_csv(RESULTS / f"69_{name.lower()}.csv")
        print(f"\n3. {name} {p[0]} -> {p[1]}:")
        print(t.round(1).to_string())

    rows = []
    for k in NAMES.values():
        for name, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(P[k], p), in_period(P["C2"], p), in_period(D.y, p), rng)
            rows.append({"comparison": f"{k} vs C2", "period": name, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "69_compare.csv", index=False)
    print("\n4. Differences in MAE (candidate minus C2; negative = candidate better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    v = C[C.period == "VALIDATION"].set_index("comparison")
    pick = v["diff"].idxmin()
    ok = v.loc[pick, "diff"] < -TOL_MW and v.loc[pick, "verdict"] == "clearly BETTER"
    print(f"\n5. Best on VALIDATION: {pick} ({v.loc[pick, 'diff']:+.1f} MW, {v.loc[pick, 'verdict']}).")
    print("   It REPLACES C2 (wins by more than 2 MW and clearly)." if ok else
          "   It does NOT replace C2 (needs to win by more than 2 MW AND clearly on VALIDATION).")
    print("\nSaved results\\69_*.csv and results\\69_predictions.csv.gz")


if __name__ == "__main__":
    main()
