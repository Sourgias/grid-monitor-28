r"""
60_analog.py  -  similar days: correct ADMIE with what happened on days that looked like tomorrow
------------------------------------------------------------------------------------------------------
Needs   : what 53 needs, plus results\53_predictions.csv.gz (run 53 first). No extra libraries.
Writes  : results\60_grid.csv, results\60_validation.csv, results\60_test.csv, results\60_compare.csv,
          results\60_band.csv, results\60_predictions.csv.gz, results\60_fresh.csv (with --fresh-end)

IDEA (analog ensemble, Delle Monache et al. 2013, Monthly Weather Review 141(10))
  For each hour of tomorrow, find the past days whose forecasts at that hour (and the hour before
  and after) looked most like tomorrow's: ADMIE's forecasts of net load, demand and wind & solar,
  its expected surplus, and optionally season, ADMIE's recent errors and the weather forecast.
  Each variable is divided by its spread. The N closest days are the "analogs"; their actual gap to
  ADMIE (actual - ADMIE) is what happened when ADMIE said something similar. Our forecast is
  ADMIE + the median gap of the analogs, and the 5% and 95% points of those gaps give a 90% band.
  No model is trained: the method only looks up the archive.

THE RULE (as 53 and 59)
  The archive for day D holds only days already measured at 12:00 on D-1, so up to D-2.
  Every predictor of day D is known at 12:00 on D-1 (ADMIE's first forecast, calendar, D-2 errors,
  the weather forecast). Spreads are measured on days before April 2024 only.
  VALIDATION = April 2024 - December 2025: the settings are picked here only (grid below).
  TEST       = January - October 2026: already looked at for 53 and 59, so not blind.
  FRESH      = from November 2026 (--fresh-end): the honest test once the files exist.
  A new forecast replaces C2 only if it wins on VALIDATION by more than TOL_MW. Scores on the same
  hours for every forecast; differences get the day-block bootstrap of 36.
  (Called CHOOSE / CONFIRM in scripts 53-59.)

THE GRID (all combinations are tried on VALIDATION)
  predictors : P1 ADMIE only | P2 + season | P3 + season + ADMIE's recent errors |
               P4 + season + recent errors + weather forecast
  N analogs  : 10, 25, 50
  day type   : analogs from any day | only days of the same type (working day or day off)
  archive    : all past days | the last 2 years only

Run:  python 60_analog.py                (a few minutes)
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

WF_START, WF_END = "2024-04-01", "2026-10-31"     # first and last day forecast
VALIDATION = ("2024-04-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
TOL_MW = 2.0
RESULTS = PROJECT_DIR / "results"
C2_FILE = RESULTS / "53_predictions.csv.gz"
C2_COL = "C2 + curtailment + weather"
C2 = "C2 (script 53)"
MIN_ARCHIVE = 365
WEIGHT_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)

ADMIE_ONLY = ["admie", "admie_load", "admie_res", "fc_surplus"]
SEASON = ["doy_sin", "doy_cos"]
RECENT = ["err_mean_2_8", "err_midday_2_8"]
WEATHER = ["windpower_mean", "athens_shortwave_radiation", "athens_temperature_2m"]
PREDICTORS = {"P1 ADMIE only": ADMIE_ONLY,
              "P2 + season": ADMIE_ONLY + SEASON,
              "P3 + season + recent errors": ADMIE_ONLY + SEASON + RECENT,
              "P4 + season + recent errors + weather": ADMIE_ONLY + SEASON + RECENT + WEATHER}
N_ANALOGS = [10, 25, 50]
SAME_DAY_TYPE = [False, True]
ARCHIVE_DAYS = [None, 730]

m36 = load_script("36_admie_error_model.py")
m50 = load_script("50_own_forecast.py")
m53 = load_script("53_tune_2024_26.py")


# ------------------------------------------------------------------ data: one row per day, 24 hours
def build():
    y, adm, F, A, W, P = m36.build_features()
    h = m36.read(m36.HOURLY_FILE)
    K = m53.curtailment_features(y.index, F, A, h)
    V1, V2 = m50.build(y, F, P)
    Z = pd.concat([F, A, K, V2], axis=1)
    Z = Z.loc[:, ~Z.columns.duplicated()]
    cols = sorted({c for v in PREDICTORS.values() for c in v})
    missing = [c for c in cols if c not in Z]
    if missing:
        raise SystemExit(f"missing predictors: {missing}")
    off = ((F["weekend"] == 1) | (F["holiday"] == 1) | (F.get("bridge_day", 0) == 1)).astype(int)

    days, zs, gaps, admd, offd, stamps = [], [], [], [], [], []
    gap = (y - adm)
    for day, pos in Z.groupby(Z.index.normalize()).indices.items():
        if len(pos) != 24:
            continue
        idx = Z.index[pos]
        if not (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all():
            continue
        days.append(day)
        zs.append(Z[cols].iloc[pos].to_numpy("float64"))
        gaps.append(gap.reindex(idx).to_numpy("float64"))
        admd.append(adm.reindex(idx).to_numpy("float64"))
        offd.append(int(off.iloc[pos].max()))
        stamps.append(idx)
    D = {"days": pd.DatetimeIndex(days), "Z": np.stack(zs), "gap": np.stack(gaps), "adm": np.stack(admd),
         "off": np.array(offd), "stamps": stamps, "cols": cols}
    D["ok_arch"] = np.isfinite(D["gap"]).all(1)
    D["ok_fc"] = np.isfinite(D["adm"]).all(1)
    early = D["days"] < pd.Timestamp(WF_START)
    D["sd"] = np.nanstd(D["Z"][early].reshape(-1, len(cols)), axis=0)
    D["sd"] = np.where(D["sd"] > 1e-9, D["sd"], 1.0)
    return y, adm, D


# ------------------------------------------------------------------ the analog search
def analog_forecast(D, cfg, first, last):
    """Forecast every day from `first` to `last`: ADMIE + median analog gap; also the 5%/95% points."""
    pset, n, same_type, arch_days = cfg
    ci = [D["cols"].index(c) for c in PREDICTORS[pset]]
    Z = D["Z"][:, :, ci] / D["sd"][ci]
    Z = np.where(np.isfinite(Z), Z, 0.0)                    # a missing value counts as "no difference"
    rows_mid, rows_lo, rows_hi, idx_all = [], [], [], []
    target = np.flatnonzero((D["days"] >= pd.Timestamp(first)) & (D["days"] <= pd.Timestamp(last)) & D["ok_fc"])
    for t in target:
        d = D["days"][t]
        arch = D["ok_arch"] & (D["days"] <= d - pd.Timedelta(days=2))
        if arch_days:
            arch &= D["days"] > d - pd.Timedelta(days=arch_days)
        if same_type:
            arch &= D["off"] == D["off"][t]
        a = np.flatnonzero(arch)
        if len(a) < max(n, MIN_ARCHIVE // (3 if same_type else 1)):
            continue
        sq = (Z[a] - Z[t]) ** 2                             # (archive days, 24 hours, predictors)
        win = sq.copy()                                     # the hour itself + the hour before and after
        win[:, 1:] += sq[:, :-1]
        win[:, :-1] += sq[:, 1:]
        dist = np.sqrt(win).sum(axis=2)                     # (archive days, 24)
        best = np.argpartition(dist, n - 1, axis=0)[:n]     # the n closest days, separately for each hour
        g = D["gap"][a][best, np.arange(24)]                # (n, 24) their gaps to ADMIE
        rows_mid.append(D["adm"][t] + np.median(g, axis=0))
        rows_lo.append(D["adm"][t] + np.quantile(g, 0.05, axis=0))
        rows_hi.append(D["adm"][t] + np.quantile(g, 0.95, axis=0))
        idx_all.append(D["stamps"][t])
    idx = pd.DatetimeIndex(np.concatenate([i.to_numpy() for i in idx_all]))
    return (pd.Series(np.concatenate(rows_mid), idx), pd.Series(np.concatenate(rows_lo), idx),
            pd.Series(np.concatenate(rows_hi), idx))


def cfg_name(cfg):
    pset, n, same_type, arch_days = cfg
    return (f"{pset.split()[0]}, N={n}, {'same day type' if same_type else 'any day'}, "
            f"{'last 2 years' if arch_days else 'all past days'}")


# ------------------------------------------------------------------ scoring (as 59)
def metrics(f, y):
    d = pd.DataFrame({"f": f, "y": y}).dropna()
    e = d["f"] - d["y"]
    return {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "Bias": e.mean(),
            "R2": 1 - (e ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum(), "hours": len(d)}


def table(P, y, period):
    return pd.DataFrame({k: metrics(in_period(P[k], period), in_period(y, period)) for k in P}).T


def blend_monthly(a, b, y):
    """w*a + (1-w)*b, with w for each month chosen on the months before it only (0.5 until 3 months exist)."""
    d = pd.DataFrame({"a": a, "b": b, "y": y}).dropna(subset=["a", "b"])
    month = d.index.to_period("M")
    out = pd.Series(index=d.index, dtype=float)
    for m in month.unique():
        past = d[(month < m) & d["y"].notna()]
        w = 0.5
        if past.index.to_period("M").nunique() >= 3:
            w = min(WEIGHT_GRID, key=lambda v: (v * past["a"] + (1 - v) * past["b"] - past["y"]).abs().mean())
        cur = month == m
        out[cur] = w * d.loc[cur, "a"] + (1 - w) * d.loc[cur, "b"]
    return out


def main():
    ap = argparse.ArgumentParser(description="Analog ensemble (similar days) against C2 of script 53.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-09 "
                                                      "(needs the November files in 31/33 and 53 re-run)")
    args = ap.parse_args()
    last = args.fresh_end or WF_END
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)

    y, adm, D = build()
    print(f"{len(D['days'])} complete days, {int(D['ok_arch'].sum())} usable as analogs, "
          f"{len(D['cols'])} predictors available")
    c2 = pd.read_csv(C2_FILE, index_col=0, parse_dates=True) if C2_FILE.exists() else None
    if c2 is None:
        raise SystemExit(f"{C2_FILE.name} not found: run 53 first")

    # 1. the grid, scored on VALIDATION only
    grid, rows = list(itertools.product(PREDICTORS, N_ANALOGS, SAME_DAY_TYPE, ARCHIVE_DAYS)), []
    yv = in_period(y, VALIDATION)
    for cfg in grid:
        t0 = time.time()
        mid, _, _ = analog_forecast(D, cfg, *VALIDATION)
        e = (mid - yv).dropna()
        rows.append({"setting": cfg_name(cfg), "MAE_validation": e.abs().mean(), "hours": len(e)})
        print(f"  {cfg_name(cfg):<55} MAE {e.abs().mean():6.1f}   {time.time() - t0:4.0f} s")
    G = pd.DataFrame(rows).sort_values("MAE_validation")
    G.to_csv(RESULTS / "60_grid.csv", index=False)
    best_cfg = grid[[cfg_name(c) for c in grid].index(G.iloc[0]["setting"])]
    print(f"\n  best setting on VALIDATION: {cfg_name(best_cfg)}")

    # 2. the picked setting over the whole period, with C2 and the blends, on the same hours
    mid, lo, hi = analog_forecast(D, best_cfg, WF_START, last)
    A = "Analog ensemble (picked on validation)"
    preds = {"ADMIE published": c2["ADMIE published"], "ADMIE minus its usual offset": c2["ADMIE minus its usual offset"],
             C2: c2[C2_COL], A: mid}
    Pdf = pd.DataFrame(preds).dropna()
    yy = y.reindex(Pdf.index)
    Pdf, yy = Pdf[yy.notna()], yy[yy.notna()]
    Pdf["Blend 50/50: analog + C2"] = (Pdf[A] + Pdf[C2]) / 2
    Pdf["Blend, monthly weight: analog + C2"] = blend_monthly(Pdf[A], Pdf[C2], yy)
    Pdf = Pdf.dropna()
    yy = yy.reindex(Pdf.index)
    Pdf.assign(actual=yy, analog_lo=lo.reindex(Pdf.index), analog_hi=hi.reindex(Pdf.index)).to_csv(
        RESULTS / "60_predictions.csv.gz", compression="gzip")

    va = table(Pdf, yy, VALIDATION)
    va.to_csv(RESULTS / "60_validation.csv")
    print(f"\n1. VALIDATION {VALIDATION[0]} -> {VALIDATION[1]} ({int(va['hours'].iloc[0])} hours, the same for all):")
    print(va.round(2).to_string())
    new = [A, "Blend 50/50: analog + C2", "Blend, monthly weight: analog + C2"]
    pick = min(new, key=lambda k: va.loc[k, "MAE"])
    if va.loc[C2, "MAE"] - va.loc[pick, "MAE"] <= TOL_MW:
        print(f"  best new forecast: {pick}, but it does not beat C2 by more than {TOL_MW} MW -> keep C2")
        pick = C2
    print(f"  -> PICKED: {pick}")

    te = table(Pdf, yy, TEST)
    te.to_csv(RESULTS / "60_test.csv")
    print(f"\n2. TEST {TEST[0]} -> {TEST[1]} (already seen for 53 and 59: not blind):")
    print(te.round(2).to_string())
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)]
    if fresh:
        fr = table(Pdf, yy, fresh)
        fr.to_csv(RESULTS / "60_fresh.csv")
        print(f"\n3. FRESH {fresh[0]} -> {fresh[1]} (the honest test):")
        print(fr.round(2).to_string())
        periods.append(("FRESH", fresh))

    # 3. are the differences real?
    rng = np.random.default_rng(42)
    rows = []
    for a in new:
        for pname, p in periods:
            d, lo_, hi_, v = m36.boot_diff(in_period(Pdf[a], p), in_period(Pdf[C2], p), in_period(yy, p), rng)
            rows.append({"comparison": f"{a} vs {C2}", "period": pname, "diff": d, "ci_lo": lo_, "ci_hi": hi_,
                         "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "60_compare.csv", index=False)
    print("\nDifferences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    # 4. bonus: the analogs' own 90% band
    band = pd.DataFrame({"lo": lo, "hi": hi, "y": y}).dropna()
    rows = []
    for pname, p in periods:
        b = in_period(band, p)
        rows.append({"period": pname, "inside_%": 100 * ((b.y >= b.lo) & (b.y <= b.hi)).mean(),
                     "mean_width_MW": (b.hi - b.lo).mean()})
    B = pd.DataFrame(rows)
    B.to_csv(RESULTS / "60_band.csv", index=False)
    print("\nThe analogs' 90% band (5% and 95% of the analog gaps):")
    print(B.round(1).to_string(index=False))
    print("\nSaved results\\60_*.csv and results\\60_predictions.csv.gz")


if __name__ == "__main__":
    main()
