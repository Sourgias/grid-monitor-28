r"""
64_analog_weights.py  -  similar days with TUNED weights: which conditions should count more?
------------------------------------------------------------------------------------------------------
Needs   : what 60 needs, plus results\53_predictions.csv.gz (C2) and results\60_grid.csv (run 60 first)
Writes  : results\64_weights.csv, results\64_search.csv, results\64_validation.csv, results\64_test.csv,
          results\64_fresh.csv (with --fresh-end), results\64_compare.csv, results\64_predictions.csv.gz

THE QUESTION
  The analog ensemble measures how alike two days are with
      distance = sum over conditions i of  w_i / spread_i * sqrt( sum over hour-1, hour, hour+1 of difference^2 )
  Delle Monache et al. (2013) set every weight w_i to 1 and list tuning them as future work; script 60 did the
  same (it only chose WHICH conditions to use, i.e. weights of 0 or 1). Here the weights are tuned: should
  ADMIE's wind & solar forecast count more than its demand forecast, the weather more than the season ...?

HOW
  Conditions: all of 60's (ADMIE's net load, demand and wind & solar forecasts, expected surplus, season,
  ADMIE's recent errors, the weather forecast), in 10 groups. The other settings (number of similar days,
  same day type or not, archive length) are the ones 60 picked on validation (read from 60_grid.csv).
  Start from equal weights (= the paper) and change one weight at a time among WEIGHT_VALUES, keeping a change
  only if the validation error drops by more than MIN_GAIN_MW (coordinate descent, at most PASSES passes).

THE RULE (as 53-63)
  VALIDATION = April 2024 - December 2025: the weights are tuned here only, so its score is optimistic.
  TEST       = January - October 2026 (already looked at for 53-63: not blind, but never used to tune here).
  FRESH      = from 1 November 2026 (--fresh-end): kept for testing only (used before for 60 and 61).
  The tuned weights must beat equal weights on TEST and FRESH for the gain to count; day-block bootstrap of 36.

Run:  python 64_analog_weights.py --fresh-end 2026-12-08     (several minutes: each try is one validation run)
"""

import argparse
import re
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
WEIGHT_VALUES = [0.0, 0.5, 1.0, 2.0, 4.0]
MIN_GAIN_MW = 0.5
PASSES = 3
C2_COL = "C2 + curtailment + weather"

m60 = load_script("60_analog.py")
m36 = m60.m36

GROUPS = {
    "ADMIE net load forecast": ["admie"],
    "ADMIE demand forecast": ["admie_load"],
    "ADMIE wind & solar forecast": ["admie_res"],
    "expected surplus": ["fc_surplus"],
    "season": ["doy_sin", "doy_cos"],
    "ADMIE's recent errors, all day": ["err_mean_2_8"],
    "ADMIE's recent errors, midday": ["err_midday_2_8"],
    "wind forecast": ["windpower_mean"],
    "sunshine forecast": ["athens_shortwave_radiation"],
    "temperature forecast": ["athens_temperature_2m"],
}


def settings_from_60():
    """N, same day type and archive length that 60 picked on validation (its grid's best row)."""
    g = pd.read_csv(RESULTS / "60_grid.csv").sort_values("MAE_validation").iloc[0]["setting"]
    n = int(re.search(r"N=(\d+)", g).group(1))
    same = "same day type" in g
    arch = 730 if "last 2 years" in g else None
    return n, same, arch, g


def forecast(D, w, n, same, arch, first, last):
    """60's analog search with a weight per condition column (w scales each column after the spread)."""
    Z = D["Z"] / D["sd"] * w
    Z = np.where(np.isfinite(Z), Z, 0.0)
    keep = w > 0
    Z = Z[:, :, keep]
    mids, idx = [], []
    target = np.flatnonzero((D["days"] >= pd.Timestamp(first)) & (D["days"] <= pd.Timestamp(last)) & D["ok_fc"])
    for t in target:
        d = D["days"][t]
        arc = D["ok_arch"] & (D["days"] <= d - pd.Timedelta(days=2))
        if arch:
            arc &= D["days"] > d - pd.Timedelta(days=arch)
        if same:
            arc &= D["off"] == D["off"][t]
        a = np.flatnonzero(arc)
        if len(a) < max(n, m60.MIN_ARCHIVE // (3 if same else 1)):
            continue
        sq = (Z[a] - Z[t]) ** 2
        win = sq.copy()
        win[:, 1:] += sq[:, :-1]
        win[:, :-1] += sq[:, 1:]
        dist = np.sqrt(win).sum(axis=2)
        best = np.argpartition(dist, n - 1, axis=0)[:n]
        g = D["gap"][a][best, np.arange(24)]
        mids.append(D["adm"][t] + np.median(g, axis=0))
        idx.append(D["stamps"][t])
    return pd.Series(np.concatenate(mids), pd.DatetimeIndex(np.concatenate([i.to_numpy() for i in idx])))


def main():
    ap = argparse.ArgumentParser(description="Tune the condition weights of the similar-days method.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    last = args.fresh_end or TEST[1]
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(42)

    m60.PREDICTORS = {"all": sorted({c for v in GROUPS.values() for c in v})}
    y, adm, D = m60.build()
    cols = D["cols"]
    n, same, arch, name60 = settings_from_60()
    print(f"settings from 60: N={n}, {'same day type' if same else 'any day'}, "
          f"{'last 2 years' if arch else 'all past days'}  (60's best: {name60})")
    gidx = {gname: [cols.index(c) for c in cs] for gname, cs in GROUPS.items()}

    def wvec(wg):
        w = np.zeros(len(cols))
        for gname, v in wg.items():
            w[gidx[gname]] = v
        return w

    yv = in_period(y, VALIDATION)
    cache = {}

    def score(wg):
        key = tuple(wg[g] for g in GROUPS)
        if key not in cache:
            if not any(key):
                cache[key] = np.inf
            else:
                f = forecast(D, wvec(wg), n, same, arch, *VALIDATION)
                cache[key] = (f - yv).dropna().abs().mean()
        return cache[key]

    # coordinate descent from equal weights
    wg = {g: 1.0 for g in GROUPS}
    equal = score(wg)
    rows = [{"step": 0, "change": "all weights 1 (as the paper)", "MAE_validation": equal}]
    print(f"\nequal weights: validation MAE {equal:.1f}")
    t0, step = time.time(), 0
    for p in range(PASSES):
        changed = False
        for g in GROUPS:
            cur = score(wg)
            best_v, best_e = wg[g], cur
            for v in WEIGHT_VALUES:
                if v == wg[g]:
                    continue
                e = score({**wg, g: v})
                if e < best_e - MIN_GAIN_MW:
                    best_v, best_e = v, e
            if best_v != wg[g]:
                step += 1
                rows.append({"step": step, "change": f"{g}: {wg[g]:g} -> {best_v:g}", "MAE_validation": best_e})
                print(f"  pass {p + 1}: {g:<32} {wg[g]:g} -> {best_v:g}   validation MAE {best_e:6.1f}   "
                      f"({time.time() - t0:4.0f} s)")
                wg[g] = best_v
                changed = True
        if not changed:
            break
    pd.DataFrame(rows).to_csv(RESULTS / "64_search.csv", index=False)
    W = pd.DataFrame({"condition": list(GROUPS), "weight_equal": 1.0, "weight_tuned": [wg[g] for g in GROUPS]})
    W.to_csv(RESULTS / "64_weights.csv", index=False)
    print("\nTuned weights (1 = as in the paper, 0 = not used):")
    print(W.to_string(index=False))

    # whole period with both weight sets, next to C2, on the same hours
    c2 = pd.read_csv(RESULTS / "53_predictions.csv.gz", index_col=0, parse_dates=True)
    P = pd.DataFrame({
        "ADMIE published": c2["ADMIE published"],
        "C2 (script 53)": c2[C2_COL],
        "Similar days, equal weights": forecast(D, wvec({g: 1.0 for g in GROUPS}), n, same, arch, VALIDATION[0], last),
        "Similar days, tuned weights": forecast(D, wvec(wg), n, same, arch, VALIDATION[0], last),
    }).dropna()
    yy = y.reindex(P.index)
    P, yy = P[yy.notna()], yy[yy.notna()]
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh)] if fresh else [])
    for pn, p in periods:
        t = m60.table(P, yy, p)
        t.to_csv(RESULTS / f"64_{pn.lower()}.csv")
        note = {"VALIDATION": "(weights tuned here: optimistic)", "TEST": "(not used for tuning)",
                "FRESH": "(kept for testing)"}[pn]
        print(f"\n{pn} {p[0]} -> {p[1]} {note}:")
        print(t.round(1).to_string())

    rows = []
    for a, b in [("Similar days, tuned weights", "Similar days, equal weights"),
                 ("Similar days, tuned weights", "C2 (script 53)")]:
        for pn, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(P[a], p), in_period(P[b], p), in_period(yy, p), rng)
            rows.append({"comparison": f"{a} vs {b}", "period": pn, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "64_compare.csv", index=False)
    print("\nDifferences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))
    P.assign(actual=yy).to_csv(RESULTS / "64_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\64_*.csv and results\\64_predictions.csv.gz")


if __name__ == "__main__":
    main()
