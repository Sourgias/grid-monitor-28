r"""
56_price_features.py  -  do day-ahead prices help the corrected forecast?
---------------------------------------------------------------------------------------
Needs   : what 53 needs, plus data\prices\prepared\prices_hourly.csv.gz (55)
Writes  : results\56_scores.csv, results\56_compare.csv, results\56_by_hour.csv,
          results\56_price_hours.csv

TIMING (the whole point)
  The day-ahead market clears the prices for day D at about 13:00-14:00 Greek time on D-1, AFTER our
  12:00 forecast moment. So D's own prices can NOT be used. Yesterday's prices (D-1) were published on
  D-2 and ARE known at 12:00 on D-1. They are one day fresher than the grid meters, which reach only D-2.

CANDIDATES (all = C2 of 53 plus something; same walk-forward, Ridge + trees average)
  C2              : the final model of 53 (reference)
  P1 + yesterday  : C2 + prices known at noon:
                      price at the same hour on D-1 and D-7, D-1 lowest price, D-1 midday mean (11-15h),
                      D-1 hours at or below zero, days with an hour <= 0 among D-1..D-7
  P2 CHEAT        : P1 + D's own prices (same hour, lowest, hours <= 0). NOT possible in real life:
                      an upper bound for how much the prices know, never a candidate.

THE RULE
  P1 is compared with C2 on CHOOSE (Apr 2024 - Dec 2025); it replaces C2 only if it wins there by more
  than 2 MW. CONFIRM (2026) is then reported for both. (2026 was already looked at in 53, so this test
  is honest about the choice, but not as blind as 53's first look.)
"""

import time
import warnings

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

warnings.filterwarnings("ignore")
PRICES = PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz"
RESULTS = PROJECT_DIR / "results"
TOL = 2.0

m53 = load_script("53_tune_2024_26.py")
m36, m50 = m53.m36, m53.m50


def price_series():
    p = pd.read_csv(PRICES)
    t = pd.to_datetime(p["date"]) + pd.to_timedelta(p["hour"], unit="h")
    return pd.Series(p["price"].to_numpy(), index=t).groupby(level=0).mean().sort_index()


def price_features(idx, s, cheat=False):
    day = idx.normalize()
    hour = idx.hour
    daily_min = s.groupby(s.index.normalize()).min()
    daily_le0 = (s <= 0).groupby(s.index.normalize()).sum()
    mid = s[(s.index.hour >= 11) & (s.index.hour <= 15)]
    daily_mid = mid.groupby(mid.index.normalize()).mean()
    at = lambda k: s.reindex(day - pd.Timedelta(days=k) + pd.to_timedelta(hour, unit="h")).to_numpy()
    by_day = lambda ser, k: ser.reindex(day - pd.Timedelta(days=k)).to_numpy()
    K = pd.DataFrame(index=idx)
    K["price_d1_same_hour"] = at(1)
    K["price_d7_same_hour"] = at(7)
    K["price_d1_min"] = by_day(daily_min, 1)
    K["price_d1_midday"] = by_day(daily_mid, 1)
    K["price_d1_hours_le0"] = by_day(daily_le0, 1)
    K["price_days_le0_1_7"] = np.nansum(np.column_stack([(by_day(daily_le0, k) > 0) for k in range(1, 8)]), axis=1)
    if cheat:
        K["CHEAT_price_d0_same_hour"] = at(0)
        K["CHEAT_price_d0_min"] = by_day(daily_min, 0)
        K["CHEAT_price_d0_hours_le0"] = by_day(daily_le0, 0)
    return K


def main():
    rng = np.random.default_rng(42)
    s = price_series()
    y, adm, F, A, W, P = m36.build_features()
    h = m36.read(m36.HOURLY_FILE)
    K = m53.curtailment_features(y.index, F, A, h)
    V1, V2 = m50.build(y, F, P)
    WX = V2[[c for c in V2 if c not in V1 and c not in K and c not in F and c not in A]]
    PF = price_features(y.index, s)
    PC = price_features(y.index, s, cheat=True)
    print(f"price inputs: {PF.shape[1]} known at noon, {PC.shape[1] - PF.shape[1]} cheat; "
          f"rows with yesterday's price: {PF['price_d1_same_hour'].notna().mean():.1%}")

    m36.WF_START, m36.WF_END = m53.WF_START, m53.WF_END
    cands = {"C2 (final model of 53)": [F, A, K, WX],
             "P1 C2 + yesterday's prices": [F, A, K, WX, PF],
             "P2 CHEAT: + tomorrow's own prices": [F, A, K, WX, PC]}
    preds = {"ADMIE minus its usual offset": m36.wf_bias_corrected(y, adm)}
    for name, parts in cands.items():
        X = pd.concat(parts, axis=1)
        X = X.loc[:, ~X.columns.duplicated()]
        t0 = time.time()
        r = m53.wf(X, y, adm, m36.ridge, True)
        g = m53.wf(X, y, adm, m36.hgb_ae, False)
        preds[name] = (r + g) / 2
        print(f"  {name:<36} {time.time() - t0:5.0f} s")
    Pdf = pd.DataFrame(preds).dropna()
    yy = y.reindex(Pdf.index)
    pd.set_option("display.width", 220)

    rows = []
    for pname, p in [("CHOOSE", m53.CHOOSE), ("CONFIRM", m53.CONFIRM)]:
        for k in Pdf:
            rows.append({"period": pname, "forecast": k, **m53.metrics(m36.in_period(Pdf[k], p), m36.in_period(yy, p))})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "56_scores.csv", index=False)
    print("\n1. Scores (MW):")
    print(S.round(2).to_string(index=False))

    names = list(cands)
    ch = S[S.period == "CHOOSE"].set_index("forecast")["MAE"]
    gain = ch[names[0]] - ch[names[1]]
    pick = names[1] if gain > TOL else names[0]
    print(f"\n  P1 vs C2 on CHOOSE: {gain:+.1f} MW better  ->  PICKED: {pick}")

    comp = []
    for a, b in [(names[1], names[0]), (names[2], names[0])]:
        for pname, p in [("CHOOSE", m53.CHOOSE), ("CONFIRM", m53.CONFIRM)]:
            d, lo, hi, v = m36.boot_diff(m36.in_period(Pdf[a], p), m36.in_period(Pdf[b], p), m36.in_period(yy, p), rng)
            comp.append({"comparison": f"{a} vs {b}", "period": pname, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(comp)
    C.to_csv(RESULTS / "56_compare.csv", index=False)
    print("\n2. Differences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    E = Pdf.sub(yy, axis=0).abs()
    bh = E.groupby(E.index.hour).mean()
    bh.index.name = "hour"
    bh.round(1).to_csv(RESULTS / "56_by_hour.csv")
    print("\n3. MAE by hour of day, whole period:")
    print(bh.round(0).T.to_string())

    pr = s.reindex(E.index)
    grp = np.where(pr <= 0, "price <= 0", np.where(pr.notna(), "price > 0", "no price"))
    ph = E.groupby(grp).mean()
    ph.insert(0, "hours", pd.Series(grp).value_counts().reindex(ph.index).to_numpy())
    ph.round(1).to_csv(RESULTS / "56_price_hours.csv")
    print("\n4. MAE by the hour's (real) price, whole period:")
    print(ph.round(0).to_string())
    print("\nSaved results\\56_*.csv")


if __name__ == "__main__":
    main()
