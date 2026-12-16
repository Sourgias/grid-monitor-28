r"""
63_analog_feature.py  -  similar days as an INPUT to the correction model (stacking)
------------------------------------------------------------------------------------------------------
Needs   : what 53 and 60 need, plus results\53_predictions.csv.gz (C2, run 53 first)
Writes  : results\63_validation.csv, results\63_test.csv, results\63_fresh.csv (with --fresh-end),
          results\63_compare.csv, results\63_by_day_type.csv, results\63_predictions.csv.gz

THE IDEA
  60-62 used similar days as a forecast of its own and mixed it with C2 by fixed or monthly weights.
  Here the correction model (Ridge + trees, as C2) gets what the similar days said as extra inputs and
  learns, from the training months, WHEN to trust them (e.g. on holidays yes, on curtailment middays no):
    net gap      the median gap (actual - ADMIE) of the 10 most similar days, hour by hour
    net spread   the 5%-95% width of those gaps: how much the similar days disagree
    demand gap   the same for demand (62's similar days for demand, with the sunshine forecast)
  For every past day the similar days come only from days before it (archive up to D-2), so the
  inputs are known at 12:00 on D-1 for training days as well as forecast days.

CANDIDATES (same walk-forward and Ridge + trees average as 57, so the comparison is like for like)
  R    C2's inputs, refitted here                                             (reference)
  K1   R + net gap and spread
  K2   R + net gap, spread and demand gap
  and C2 as saved by 53.

THE RULE (as 53-62)
  VALIDATION = April 2024 - December 2025: chosen here.  TEST = January - October 2026 (not blind).
  FRESH = from 1 November 2026 (--fresh-end): kept for testing only (used before for 60 and 61).
  A candidate replaces C2 only if it wins on VALIDATION by more than TOL_MW (and also beats R, so the
  gain is from the new inputs, not from the refit); day-block bootstrap of 36.

Run:  python 63_analog_feature.py --fresh-end 2026-12-08
"""

import argparse
import warnings

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

warnings.filterwarnings("ignore")

VALIDATION = ("2024-04-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
TOL_MW = 2.0
RESULTS = PROJECT_DIR / "results"
C2 = "C2 (script 53)"
NET_CFG = ("P3 + season + recent errors", 10, False, 730)     # similar days for net load (60's predictors)
DEM_CFG = ("D6", 10, False, 730)                               # similar days for demand (62's best)
FIRST_DAY = "2022-01-01"                                       # inputs from here (a year of archive first)

m62 = load_script("62_split_analog.py")
m57, m53, m36, m60 = m62.m57, m62.m53, m62.m36, m62.m60


def net_days(Z, F, y, adm, cols):
    """60's day arrays for net load, built from the same tables as 62"""
    load_like = pd.Series(adm, index=adm.index)
    D = m62.demand_days(Z, F, y, load_like, {"x": cols})   # gap = y - adm, base = adm: net load
    return D


def main():
    ap = argparse.ArgumentParser(description="Similar days as inputs to the correction model.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    last_day = args.fresh_end or TEST[1]
    last_month = pd.Timestamp(last_day).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(42)

    y, adm, F, X, Z, H = m62.build(last_month)
    Z = pd.concat([Z, X[[c for c in X.columns if c not in Z]]], axis=1)   # + the curtailment hints (fc_surplus)
    X_R = X[[c for c in X.columns if not c.startswith(("load_err", "res_err"))]]   # = C2's inputs
    load_act, res_act, load_fc = H["load_scada"], H["res_scada"], H["load_fc"]

    # similar days, for every day from FIRST_DAY, each from its own past only
    net_cols = m60.PREDICTORS[NET_CFG[0]]
    m60.PREDICTORS = {NET_CFG[0]: net_cols}
    Dn = net_days(Z, F, y, adm, net_cols)
    mid, lo, hi = m60.analog_forecast(Dn, NET_CFG, FIRST_DAY, last_day)
    temps, sun = m62.temperature_cols(Z), m62.sun_cols(Z)
    dem_cols = m62.DEMAND + m62.SEASON + temps + m62.RECENT + sun + ["admie_res"]
    m60.PREDICTORS = {"D6": dem_cols}
    Dd = m62.demand_days(Z, F, load_act, load_fc, {"D6": dem_cols})
    dmid, _, _ = m60.analog_forecast(Dd, DEM_CFG, FIRST_DAY, last_day)
    A = pd.DataFrame({"sd_net_gap": mid - adm, "sd_net_spread": hi - lo, "sd_demand_gap": dmid - load_fc}).reindex(X.index)
    print(f"similar-days inputs exist for {A['sd_net_gap'].notna().mean():.0%} of the training hours "
          f"(from {FIRST_DAY}; earlier hours are left empty and filled as 57 does)")

    preds = {}
    preds["R  C2's inputs, refitted"] = m57.ens(X_R, y, adm);                                      print("  R done")
    preds["K1 + similar-days net gap & spread"] = m57.ens(pd.concat([X_R, A[["sd_net_gap", "sd_net_spread"]]], axis=1), y, adm); print("  K1 done")
    preds["K2 + net gap, spread & demand gap"] = m57.ens(pd.concat([X_R, A], axis=1), y, adm);      print("  K2 done")

    c2 = pd.read_csv(RESULTS / "53_predictions.csv.gz", index_col=0, parse_dates=True)
    P = pd.DataFrame({"ADMIE published": c2["ADMIE published"], C2: c2["C2 + curtailment + weather"], **preds}).dropna()
    yy = y.reindex(P.index)
    P, yy = P[yy.notna()], yy[yy.notna()]

    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh)] if fresh else [])
    tabs = {pn: m60.table(P, yy, p) for pn, p in periods}
    for pn, t in tabs.items():
        t.to_csv(RESULTS / f"63_{pn.lower()}.csv")
    va = tabs["VALIDATION"]
    print(f"\n1. VALIDATION {VALIDATION[0]} -> {VALIDATION[1]} ({int(va['hours'].iloc[0])} hours, same for all):")
    print(va.round(1).to_string())
    new = [k for k in P if k.startswith("K")]
    pick = min(new, key=lambda k: va.loc[k, "MAE"])
    gain = min(va.loc[C2, "MAE"], va.loc["R  C2's inputs, refitted", "MAE"]) - va.loc[pick, "MAE"]
    print(f"  best new: {pick}, {'better' if gain > 0 else 'worse'} than the better of C2 and R by {abs(gain):.1f} MW "
          f"-> PICKED: {pick if gain > TOL_MW else C2}")
    print(f"\n2. TEST {TEST[0]} -> {TEST[1]} (already seen: not blind):")
    print(tabs["TEST"].round(1).to_string())
    if fresh:
        print(f"\n3. FRESH {fresh[0]} -> {fresh[1]} (kept for testing; used before for 60 and 61):")
        print(tabs["FRESH"].round(1).to_string())

    rows = []
    for k in new:
        for ref in [C2, "R  C2's inputs, refitted"]:
            for pn, p in periods:
                d, lo_, hi_, v = m36.boot_diff(in_period(P[k], p), in_period(P[ref], p), in_period(yy, p), rng)
                rows.append({"comparison": f"{k} vs {ref}", "period": pn, "diff": d, "ci_lo": lo_, "ci_hi": hi_, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "63_compare.csv", index=False)
    print("\nDifferences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    err = P.drop(columns="ADMIE published").sub(yy, axis=0).abs()
    err["day type"] = m62.day_type(F, err.index)
    B = err.groupby("day type").mean().T
    B.loc["hours"] = err.groupby("day type").size()
    B.to_csv(RESULTS / "63_by_day_type.csv")
    print("\n4. MAE by kind of day, April 2024 onwards (MW):")
    print(B.round(1).to_string())
    P.assign(actual=yy).join(A).to_csv(RESULTS / "63_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\63_*.csv and results\\63_predictions.csv.gz")


if __name__ == "__main__":
    main()
