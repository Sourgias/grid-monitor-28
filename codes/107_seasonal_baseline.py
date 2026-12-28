r"""
107_seasonal_baseline.py  -  the seasonal baseline of 33 / 35 / 38, UPDATED to the periods and hours of 89
----------------------------------------------------------------------------------------------------------
Needs   : results\88_predictions.csv.gz, results\74_predictions.csv.gz, results\71_predictions.csv.gz
          (as 89); prepared hourly table (31) for the past measurements
Writes  : results\107_seasonal_baseline.csv, results\107_compare.csv

WHY
  This is not a new baseline. 33 and 35 already score the seasonal naive (same hour, 7 days ago) and 38 has
  it as "same hour last week", but on earlier periods, before the 2024-2026 split existed. Those numbers
  cannot stand next to ADMIE, tuned C2 and the blend. This script updates them to the hours of 89.

WHAT IT DOES (no model is trained, nothing is chosen)
  Baselines, all known at 12:00 on D-1 (the latest public measurements are those of D-2):
    seasonal naive : actual net load of the same hour 7 days earlier (same weekday)
    2-day naive    : actual net load of the same hour 2 days earlier
    7-day mean     : mean of the same hour over days D-2 to D-8
  If the hour 7 days earlier is missing, the same hour 14 days earlier is used; if the hour 2 days
  earlier is missing, 3 days earlier. The number of filled hours is printed.
  Then MAE on validation, test and fresh, and the difference from the seasonal naive with the
  day-block bootstrap of 36.

Run:  python 107_seasonal_baseline.py            (a few seconds)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import at, in_period, load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
m89 = load_script("89_two_models_leaderboard.py")
PERIODS = m89.PERIODS[:3]
NAMES = {m89.BASE: "tuned C2 (70)", "blend L5 + C2 (71, Giorgos)": "blend L5 + C2 (71)",
         "ADMIE published (reference)": "ADMIE published"}
SEASONAL = "seasonal naive (same hour, 7 days ago)"


def main():
    pd.set_option("display.width", 200)
    cols, actual = {}, None
    for f, c, name in m89.SOURCES:
        p = m36.read(RESULTS / f)
        cols[name] = p[c]
        if actual is None:
            actual = p["actual"]
    P = pd.DataFrame(cols)
    P["actual"] = actual.reindex(P.index)
    P = P.dropna()                                   # exactly the hours of 89
    y = P.pop("actual")
    P = P[list(NAMES)].rename(columns=NAMES)

    past = m36.read(m36.HOURLY_FILE)["residual_actual"]
    chk = (past.reindex(P.index) - y).abs().max()
    print(f"Hours: {len(P)}. Largest |hourly table - actual of 88| = {chk:.3f} MW (should be 0)")

    def lag(k):
        return pd.Series(at(past, P.index - pd.Timedelta(days=k)), P.index)

    s7, s2 = lag(7), lag(2)
    print(f"Filled from 14 days: {int(s7.isna().sum())} h; filled from 3 days: {int(s2.isna().sum())} h")
    P[SEASONAL] = s7.fillna(lag(14))
    P["naive (same hour, 2 days ago)"] = s2.fillna(lag(3))
    P["mean of same hour, days 2-8"] = pd.concat([lag(k) for k in range(2, 9)], axis=1).mean(axis=1)
    print("Still missing:", P.isna().sum().sum())

    T = pd.DataFrame({pn: {k: (in_period(P[k], p) - in_period(y, p)).abs().mean() for k in P} for pn, p in PERIODS})
    T.loc["hours"] = [len(in_period(y, p)) for _, p in PERIODS]
    T.to_csv(RESULTS / "107_seasonal_baseline.csv")
    print("\nMAE (MW):")
    print(T.round(1).to_string())

    rng = np.random.default_rng(107)
    rows = []
    for k in P:
        if k == SEASONAL:
            continue
        for pn, p in PERIODS:
            d, lo, hi, v = m36.boot_diff(in_period(P[k], p), in_period(P[SEASONAL], p), in_period(y, p), rng)
            rows.append({"forecast": k, "period": pn, "diff vs seasonal naive": d, "ci_lo": lo, "ci_hi": hi,
                         "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "107_compare.csv", index=False)
    print("\nMinus the seasonal naive, 95% day-block bootstrap (negative = better):")
    print(C.round(1).to_string(index=False))
    print("\nSaved results\\107_*.csv")


if __name__ == "__main__":
    main()
