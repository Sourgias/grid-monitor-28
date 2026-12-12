r"""
66_error_analysis.py  -  where is C2's remaining error, and how much of it could any input remove?
------------------------------------------------------------------------------------------------------
Needs   : what 53 needs, results\53_predictions.csv.gz, data\prices\prepared\prices_hourly.csv.gz
Writes  : results\66_by_*.csv, results\66_concentration.csv, results\66_oracle.csv,
          results\66_oracle_by_part.csv, results\66_oracle_compare.csv, results\66_predictions.csv.gz

PART 1  BREAKDOWN (no model is trained; reads C2's saved forecasts from 53)
  C2's MAE and its SHARE of the total absolute error, by hour, part of the day, day type, month,
  curtailment hours (day-ahead price <= 0), and hours where ADMIE forecast a surplus (RES > demand).
  Plus concentration: how much of the error comes from the worst 10% of days.
  Shown for VALIDATION, TEST and FRESH (FRESH has no prices: curtailment = unknown there).

PART 2  ORACLES ("cheating" upper bounds; never a forecast, only a ceiling)
  C2 is refitted exactly as in 53 (same walk-forward, Ridge + trees averaged), then again with
  something added that is NOT known at 12:00 on D-1:
    O1 actual weather     ERA5 for tomorrow instead of the weather forecast
    O2 actual price       tomorrow's day-ahead price (published ~13:00 on D-1, so just too late)
    O3 actual RES         what wind & solar really produced (perfect RES knowledge)
    O4 actual demand      what demand really was (perfect demand knowledge)
  The gain of each oracle over the refit says how much error is due to not knowing that thing.
  If even the perfect-weather oracle gains little, no weather feature can give a large jump.
  ERA5 and prices end on 31 Oct 2026, so the oracles are scored on VALIDATION and TEST only.

Run:  python 66_error_analysis.py --fresh-end 2026-12-08            (part 1 in seconds, part 2 ~15-30 min)
      python 66_error_analysis.py --fresh-end 2026-12-08 --no-oracle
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
VALIDATION = ("2024-04-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
C2_COL = "C2 + curtailment + weather"
PRICES = PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz"
PARTS_OF_DAY = {"night 00-06": range(0, 7), "morning 07-08": range(7, 9), "solar 09-17": range(9, 18),
                "evening 18-23": range(18, 24)}

m53 = load_script("53_tune_2024_26.py")
m36, m50 = m53.m36, m53.m50


def load_prices():
    p = pd.read_csv(PRICES, index_col=0, parse_dates=True)
    p.index = p.index + pd.to_timedelta(p["hour"], unit="h")
    p = p[~p.index.duplicated()].sort_index()
    return p["price"]


def part_of_day(idx):
    out = pd.Series("", index=idx)
    for name, hrs in PARTS_OF_DAY.items():
        out[np.isin(idx.hour, list(hrs))] = name
    return out


def share_table(err_c2, err_adm, groups):
    """MAE of C2 and ADMIE per group, C2's gain, and the group's share of hours and of C2's total error."""
    d = pd.DataFrame({"c2": err_c2, "adm": err_adm, "g": groups}).dropna(subset=["c2", "adm"])
    t = d.groupby("g").agg(hours=("c2", "size"), MAE_C2=("c2", "mean"), MAE_ADMIE=("adm", "mean"),
                           sum_c2=("c2", "sum"))
    t["C2_gain_vs_ADMIE"] = t["MAE_C2"] - t["MAE_ADMIE"]
    t["share_of_hours_%"] = 100 * t["hours"] / t["hours"].sum()
    t["share_of_C2_error_%"] = 100 * t["sum_c2"] / t["sum_c2"].sum()
    return t.drop(columns="sum_c2")


def main():
    ap = argparse.ArgumentParser(description="Error breakdown of C2 and oracle upper bounds.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    ap.add_argument("--no-oracle", action="store_true", help="part 1 only")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh)] if fresh else [])
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(42)

    y, adm, F, A, W, P = m36.build_features()
    c2 = pd.read_csv(RESULTS / "53_predictions.csv.gz", index_col=0, parse_dates=True)
    idx = c2.index
    yy = y.reindex(idx)
    e_c2 = (c2[C2_COL] - yy).abs()
    e_adm = (c2["ADMIE published"] - yy).abs()
    price = load_prices().reindex(idx)
    off = ((F["weekend"] == 1) | (F["holiday"] == 1)).reindex(idx)
    hol = (F["holiday"] == 1).reindex(idx)
    surplus = (A["admie_res"] - A["admie_load"]).reindex(idx) > 0

    groups = {
        "hour": pd.Series(idx.hour, index=idx),
        "part_of_day": part_of_day(idx),
        "day_type": pd.Series(np.where(hol, "holiday", np.where(off, "weekend", "working day")), index=idx),
        "month": pd.Series(idx.month, index=idx),
        "curtailment": pd.Series(np.where(price.isna(), "price unknown",
                                          np.where(price <= 0, "price <= 0 (curtailment)", "price > 0")), index=idx),
        "admie_surplus": pd.Series(np.where(surplus, "ADMIE forecast RES > demand", "no forecast surplus"),
                                   index=idx),
    }

    # ---------------------------------------------------------- PART 1: breakdown
    print("PART 1. Where is C2's error? (MAE in MW; share = % of C2's total absolute error)")
    for gname, g in groups.items():
        tabs = []
        for pn, p in periods:
            t = share_table(in_period(e_c2, p), in_period(e_adm, p), in_period(g, p))
            t.columns = pd.MultiIndex.from_product([[pn], t.columns])
            tabs.append(t)
        T = pd.concat(tabs, axis=1)
        T.to_csv(RESULTS / f"66_by_{gname}.csv")
        if gname in ("hour", "month"):
            show = T.xs("MAE_C2", axis=1, level=1).round(0)
            print(f"\n  C2 MAE by {gname}:")
            print(show.T.to_string())
        else:
            cols = ["hours", "MAE_C2", "MAE_ADMIE", "C2_gain_vs_ADMIE", "share_of_hours_%", "share_of_C2_error_%"]
            print(f"\n  by {gname}:")
            for pn, _ in periods:
                print(f"   {pn}")
                print(T[pn][cols].round(1).to_string().replace("\n", "\n     ").join(["     ", ""]))

    rows = []
    for pn, p in periods:
        e = in_period(e_c2, p).dropna()
        day = e.groupby(e.index.normalize()).sum().sort_values(ascending=False)
        for frac in (0.05, 0.10, 0.25):
            k = max(1, int(round(frac * len(day))))
            rows.append({"period": pn, "worst_days_%": int(frac * 100), "days": k,
                         "share_of_C2_error_%": 100 * day.iloc[:k].sum() / day.sum()})
        hr = e.sort_values(ascending=False)
        k = int(round(0.10 * len(hr)))
        rows.append({"period": pn, "worst_hours_%": 10, "hours": k,
                     "share_of_C2_error_%": 100 * hr.iloc[:k].sum() / hr.sum()})
    Cn = pd.DataFrame(rows)
    Cn.to_csv(RESULTS / "66_concentration.csv", index=False)
    print("\n  Concentration: share of C2's total error from the worst days / hours")
    print(Cn.round(1).to_string(index=False))

    if args.no_oracle:
        return

    # ---------------------------------------------------------- PART 2: oracles
    print("\nPART 2. Oracles: C2 refitted with inputs it cannot know at 12:00 on D-1 (upper bounds only)")
    m53.WF_START, m53.WF_END = "2024-04-01", "2026-10-01"
    m36.WF_START, m36.WF_END = m53.WF_START, m53.WF_END
    h = m36.read(m36.HOURLY_FILE)
    K = m53.curtailment_features(y.index, F, A, h)

    def weather_block(actual):
        old = m50.FC_START
        m50.FC_START = "2100-01-01" if actual else old
        try:
            V1, V2 = m50.build(y, F, P)
        finally:
            m50.FC_START = old
        return V2[[c for c in V2 if c not in V1 and c not in K and c not in F and c not in A]]

    WX_fc, WX_act = weather_block(False), weather_block(True)
    pr = load_prices().reindex(y.index)
    PR = pd.DataFrame({"price": pr, "price_le_0": (pr <= 0).astype(float).where(pr.notna()),
                       "price_day_min": pr.groupby(y.index.normalize()).transform("min")}, index=y.index)
    RES = pd.DataFrame({"actual_res": h["res_scada"].reindex(y.index)})
    DEM = pd.DataFrame({"actual_load": h["load_scada"].reindex(y.index)})

    variants = {"R  C2 refit (reference)": [F, A, K, WX_fc],
                "O1 actual weather": [F, A, K, WX_act],
                "O2 + actual price": [F, A, K, WX_fc, PR],
                "O3 + actual RES": [F, A, K, WX_fc, RES],
                "O4 + actual demand": [F, A, K, WX_fc, DEM]}
    preds = {"ADMIE published": adm[adm.index >= pd.Timestamp(m53.WF_START)]}
    t0 = time.time()
    for name, parts in variants.items():
        X = pd.concat(parts, axis=1)
        X = X.loc[:, ~X.columns.duplicated()]
        r = m53.wf(X, y, adm, m36.ridge, True)
        g = m53.wf(X, y, adm, m36.hgb_ae, False)
        preds[name] = (r + g) / 2
        print(f"  {name:<26} done ({time.time() - t0:5.0f} s)")
    Pdf = pd.DataFrame(preds).dropna()
    yo = y.reindex(Pdf.index)
    Pdf, yo = Pdf[yo.notna()], yo[yo.notna()]
    Pdf.assign(actual=yo).to_csv(RESULTS / "66_predictions.csv.gz", compression="gzip")

    op = [("VALIDATION", VALIDATION), ("TEST", TEST)]
    T = pd.DataFrame({pn: (in_period(Pdf, p).sub(in_period(yo, p), axis=0)).abs().mean() for pn, p in op})
    ref = "R  C2 refit (reference)"
    for pn, _ in op:
        T[f"{pn}_gain_vs_R"] = T[pn] - T.loc[ref, pn]
    T.to_csv(RESULTS / "66_oracle.csv")
    print("\n  MAE (MW) and gain over the refit C2:")
    print(T.round(1).to_string())

    rows = []
    for name in variants:
        if name == ref:
            continue
        for pn, p in op:
            d, lo, hi, v = m36.boot_diff(in_period(Pdf[name], p), in_period(Pdf[ref], p), in_period(yo, p), rng)
            rows.append({"comparison": f"{name} vs refit C2", "period": pn, "diff": d, "ci_lo": lo, "ci_hi": hi,
                         "verdict": v})
    pd.DataFrame(rows).to_csv(RESULTS / "66_oracle_compare.csv", index=False)

    e = Pdf.sub(yo, axis=0).abs()
    pod = part_of_day(e.index)
    rows = []
    for pn, p in op:
        ep, gp = in_period(e, p), in_period(pod, p)
        g = ep.groupby(gp).mean()
        for name in variants:
            for part in PARTS_OF_DAY:
                rows.append({"period": pn, "variant": name, "part_of_day": part, "MAE": g.loc[part, name],
                             "gain_vs_R": g.loc[part, name] - g.loc[part, ref]})
    B = pd.DataFrame(rows)
    B.to_csv(RESULTS / "66_oracle_by_part.csv", index=False)
    print("\n  Oracle gain over the refit C2 by part of day (MW, negative = the oracle is better):")
    print(B.pivot_table(index=["period", "variant"], columns="part_of_day", values="gain_vs_R")
          [list(PARTS_OF_DAY)].round(0).to_string())
    print("\nSaved results\\66_*.csv")


if __name__ == "__main__":
    main()
