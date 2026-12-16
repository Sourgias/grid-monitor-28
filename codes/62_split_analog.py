r"""
62_split_analog.py  -  similar days for DEMAND only, the correction model for wind & solar
------------------------------------------------------------------------------------------------------
Needs   : what 57 needs, plus results\53_predictions.csv.gz (C2, run 53 first)
Writes  : results\62_grid.csv, results\62_demand.csv, results\62_validation.csv, results\62_test.csv,
          results\62_fresh.csv (with --fresh-end), results\62_compare.csv, results\62_by_day_type.csv,
          results\62_predictions.csv.gz

THE IDEA
  Net load = demand - wind & solar. Script 61 showed that similar days (60) is about as good as C2 on
  ordinary hours and better on public holidays, but much worse on surplus hours, where curtailment
  cuts the wind & solar. Demand is smooth and repeats by day type: the kind of thing similar days does
  well. Curtailment is a wind & solar problem. So the two parts get different methods:
    demand        = ADMIE's demand forecast + the median demand miss of the most similar past days
    wind & solar  = 57's correction model (Ridge + trees with curtailment hints and weather forecasts)
    net load      = demand - wind & solar

CANDIDATES
  S    split, both parts by the correction model (= 57's S, recomputed)                    (reference 1)
  H1   similar-days demand - corrected wind & solar
  H2   demand = average of similar days and the correction model, minus corrected wind & solar
  H3   demand = monthly weighted mix of the two (weight from past months only), minus wind & solar
  C2   the final model of 53, read from its saved forecasts                                (reference 2)

SIMILAR DAYS FOR DEMAND (the grid, chosen on VALIDATION by the MAE of DEMAND, before any net score)
  predictors : D1 ADMIE demand forecast | D2 + season | D3 + season + temperature forecasts |
               D4 + season + temperature + ADMIE's recent demand misses | D5 D4 + sunshine forecasts |
               D6 D5 + ADMIE's wind & solar forecast
  Why the sun: the grid meters see demand MINUS rooftop solar (which sits behind the meter), so the
  measured "demand" drops on sunny middays. Without the sunshine forecast, similar days cannot see it.
  N analogs  : 10, 25, 50      day type : any day | same type (working day / day off)
  archive    : all past days | last 2 years.   Archive = days measured by 12:00 on D-1 (up to D-2).

THE RULE (as 53, 57, 60, 61)
  VALIDATION = April 2024 - December 2025: everything is chosen here.
  TEST       = January - October 2026 (already looked at for 53-61: not blind).
  FRESH      = from 1 November 2026 (--fresh-end): kept for testing only. It was used before, to judge
               C2 against the blend of 60 and the committee of 61; nothing here is chosen on it.
  A candidate replaces C2 only if it wins on VALIDATION by more than TOL_MW, on the same hours;
  differences get the day-block bootstrap of 36. (Called CHOOSE / CONFIRM in scripts 53-59.)

Run:  python 62_split_analog.py --fresh-end 2026-12-08     (the two correction models take the longest)
"""

import argparse
import itertools
import time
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
C2_COL = "C2 + curtailment + weather"
C2 = "C2 (script 53)"

m57 = load_script("57_split_forecast.py")
m53, m36 = m57.m53, m57.m36      # the same copies 57's correction models use, so the dates below reach them
m60 = load_script("60_analog.py")

DEMAND = ["admie_load"]
SEASON = ["doy_sin", "doy_cos"]
RECENT = ["load_err_mean_2_8", "load_err_d2"]


def temperature_cols(Z):
    return [c for c in Z.columns if c.endswith("temperature_2m")][:4]


def sun_cols(Z):
    return [c for c in Z.columns if "shortwave" in c][:4]


def build(last_month):
    m53.WF_END = last_month
    m36.WF_START, m36.WF_END = m53.WF_START, m53.WF_END
    y, adm, F, A, W, P = m36.build_features()
    h = m36.read(m36.HOURLY_FILE)
    K = m53.curtailment_features(y.index, F, A, h)
    V1, V2 = m53.m50.build(y, F, P)
    WX = V2[[c for c in V2 if c not in V1 and c not in K and c not in F and c not in A]]
    E = m57.part_misses(y.index, h)
    H = h.groupby(level=0).mean().reindex(y.index)
    X = pd.concat([F, A, K, WX, E], axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    Z = pd.concat([F, A, V2, E], axis=1)
    Z = Z.loc[:, ~Z.columns.duplicated()]
    return y, adm, F, X, Z, H


def demand_days(Z, F, load_act, load_fc, preds):
    """the day-by-24-hours arrays 60's analog search reads, with demand in place of net load"""
    cols = sorted({c for v in preds.values() for c in v})
    off = ((F["weekend"] == 1) | (F["holiday"] == 1) | (F.get("bridge_day", 0) == 1)).astype(int)
    gap = load_act - load_fc
    days, zs, gaps, base, offd, stamps = [], [], [], [], [], []
    for day, pos in Z.groupby(Z.index.normalize()).indices.items():
        idx = Z.index[pos]
        if len(pos) != 24 or not (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all():
            continue
        days.append(day)
        zs.append(Z[cols].iloc[pos].to_numpy("float64"))
        gaps.append(gap.reindex(idx).to_numpy("float64"))
        base.append(load_fc.reindex(idx).to_numpy("float64"))
        offd.append(int(off.iloc[pos].max()))
        stamps.append(idx)
    D = {"days": pd.DatetimeIndex(days), "Z": np.stack(zs), "gap": np.stack(gaps), "adm": np.stack(base),
         "off": np.array(offd), "stamps": stamps, "cols": cols}
    D["ok_arch"] = np.isfinite(D["gap"]).all(1)
    D["ok_fc"] = np.isfinite(D["adm"]).all(1)
    early = D["days"] < pd.Timestamp(m60.WF_START)
    D["sd"] = np.nanstd(D["Z"][early].reshape(-1, len(cols)), axis=0)
    D["sd"] = np.where(D["sd"] > 1e-9, D["sd"], 1.0)
    return D


def mae(f, y, period):
    return (in_period(f, period) - in_period(y, period)).abs().mean()


def day_type(F, idx):
    t = F.reindex(idx)
    return np.select([t["holiday"] == 1, t["weekend"] == 1], ["public holiday", "weekend"], "working day")


def main():
    ap = argparse.ArgumentParser(description="Similar days for demand, correction model for wind & solar.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08 "
                                                      "(needs 31/33/48 for the new months and 53 re-run)")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    last_day = args.fresh_end or TEST[1]
    last_month = pd.Timestamp(last_day).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(42)

    y, adm, F, X, Z, H = build(last_month)
    load_act, res_act, load_fc, res_fc = H["load_scada"], H["res_scada"], H["load_fc"], H["res_fc"]
    temps, sun = temperature_cols(Z), sun_cols(Z)
    D4 = DEMAND + SEASON + temps + RECENT
    preds = {"D1 ADMIE demand only": DEMAND,
             "D2 + season": DEMAND + SEASON,
             "D3 + season + temperature": DEMAND + SEASON + temps,
             "D4 + season + temperature + recent misses": D4,
             "D5 D4 + sunshine forecast": D4 + sun,
             "D6 D4 + sunshine + ADMIE wind & solar forecast": D4 + sun + ["admie_res"]}
    m60.PREDICTORS = preds
    D = demand_days(Z, F, load_act, load_fc, preds)
    print(f"temperature forecasts: {', '.join(temps) or 'none found'}; sunshine forecasts: {', '.join(sun) or 'none'}; "
          f"{len(D['days'])} complete days")

    # 1. similar days for demand: the grid, judged on VALIDATION demand only
    grid = list(itertools.product(preds, m60.N_ANALOGS, m60.SAME_DAY_TYPE, m60.ARCHIVE_DAYS))
    rows = []
    for cfg in grid:
        t0 = time.time()
        mid, _, _ = m60.analog_forecast(D, cfg, *VALIDATION)
        rows.append({"setting": m60.cfg_name(cfg), "demand_MAE_validation": mae(mid, load_act, VALIDATION)})
        print(f"  {m60.cfg_name(cfg):<55} demand MAE {rows[-1]['demand_MAE_validation']:6.1f}   {time.time() - t0:4.0f} s")
    G = pd.DataFrame(rows).sort_values("demand_MAE_validation")
    G.to_csv(RESULTS / "62_grid.csv", index=False)
    best_cfg = grid[[m60.cfg_name(c) for c in grid].index(G.iloc[0]["setting"])]
    print(f"\n  best demand setting on VALIDATION: {m60.cfg_name(best_cfg)}")
    Ad, _, _ = m60.analog_forecast(D, best_cfg, m60.WF_START, last_day)

    # 2. the two correction models (57's L and R) through the last month
    t0 = time.time()
    L = m57.ens(X, load_act, load_fc); print(f"  demand correction model   {time.time() - t0:5.0f} s")
    R = m57.ens(X, res_act, res_fc);   print(f"  wind & solar correction   {time.time() - t0:5.0f} s")

    c2 = pd.read_csv(RESULTS / "53_predictions.csv.gz", index_col=0, parse_dates=True)
    parts = pd.DataFrame({"Ad": Ad, "L": L, "R": R, "load": load_act}).dropna(subset=["Ad", "L", "R"])
    mix = m60.blend_monthly(parts["Ad"], parts["L"], parts["load"])
    dem = {"ADMIE demand forecast": load_fc, "Correction model (57)": parts["L"],
           "Similar days": parts["Ad"], "Average of the two": (parts["Ad"] + parts["L"]) / 2,
           "Monthly weighted mix": mix}

    P = pd.DataFrame({
        "ADMIE published": c2["ADMIE published"],
        C2: c2[C2_COL],
        "S split: both parts by the correction model": parts["L"] - parts["R"],
        "H1 similar-days demand - corrected RES": parts["Ad"] - parts["R"],
        "H2 average demand - corrected RES": dem["Average of the two"] - parts["R"],
        "H3 monthly mix demand - corrected RES": mix - parts["R"],
    }).dropna()
    yy = y.reindex(P.index)
    P, yy = P[yy.notna()], yy[yy.notna()]

    # 3. demand on its own: did similar days forecast demand better?
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh)] if fresh else [])
    la = load_act.reindex(P.index)
    Dm = pd.DataFrame({pn: {k: mae(v.reindex(P.index), la, p) for k, v in dem.items()} for pn, p in periods})
    Dm.to_csv(RESULTS / "62_demand.csv")
    print("\n1. DEMAND alone, MAE (MW), same hours:")
    print(Dm.round(1).to_string())

    # 4. net load
    tabs = {}
    for pn, p in periods:
        tabs[pn] = m60.table(P, yy, p)
        tabs[pn].to_csv(RESULTS / f"62_{pn.lower()}.csv")
    va = tabs["VALIDATION"]
    print(f"\n2. NET LOAD, VALIDATION {VALIDATION[0]} -> {VALIDATION[1]} ({int(va['hours'].iloc[0])} hours, same for all):")
    print(va.round(1).to_string())
    new = [k for k in P if k.startswith("H")]
    pick = min(new, key=lambda k: va.loc[k, "MAE"])
    gain = va.loc[C2, "MAE"] - va.loc[pick, "MAE"]
    print(f"  best new: {pick}, {'better' if gain > 0 else 'worse'} than C2 by {abs(gain):.1f} MW "
          f"-> PICKED: {pick if gain > TOL_MW else C2}")
    print(f"\n3. TEST {TEST[0]} -> {TEST[1]} (already seen: not blind):")
    print(tabs["TEST"].round(1).to_string())
    if fresh:
        print(f"\n4. FRESH {fresh[0]} -> {fresh[1]} (kept for testing; used before for 60 and 61):")
        print(tabs["FRESH"].round(1).to_string())

    rows = []
    for k in new + ["S split: both parts by the correction model"]:
        for pn, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(P[k], p), in_period(P[C2], p), in_period(yy, p), rng)
            rows.append({"comparison": f"{k} vs {C2}", "period": pn, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "62_compare.csv", index=False)
    print("\nDifferences in MAE (first minus C2; negative = better than C2), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    # 5. by kind of day, whole period: where does similar-days demand help?
    err = P.drop(columns="ADMIE published").sub(yy, axis=0).abs()
    err["day type"] = day_type(F, err.index)
    B = err.groupby("day type").mean().T
    B.loc["hours"] = err.groupby("day type").size()
    B.to_csv(RESULTS / "62_by_day_type.csv")
    print("\n5. NET LOAD MAE by kind of day, April 2024 onwards (MW):")
    print(B.round(1).to_string())

    P.assign(actual=yy, demand_similar_days=parts["Ad"].reindex(P.index), demand_model=parts["L"].reindex(P.index),
             res_model=parts["R"].reindex(P.index)).to_csv(RESULTS / "62_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\62_*.csv and results\\62_predictions.csv.gz")


if __name__ == "__main__":
    main()
