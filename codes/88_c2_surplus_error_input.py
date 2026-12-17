r"""
88_c2_surplus_error_input.py  -  tuned C2 + an input with ADMIE's recent miss on SURPLUS hours only (idea B)
-------------------------------------------------------------------------------------------------------------
Needs   : the inputs of C2 (as 53 / 70 / 87); results\70_predictions.csv.gz for the check
Writes  : results\88_validation.csv, results\88_final.csv, results\88_compare.csv, results\88_surplus_bias.csv,
          results\88_predictions.csv.gz

WHY
  87: recency weights did not help (no half-life wins on validation), and even with a 3-month half-life C2's
  bias on surplus hours of 1,500-3,000 MW stays about +330 MW in 2026. So the problem is not old memory.
  C2's inputs say "deep surplus -> large correction", and that relation changed. C2 already sees recent ADMIE
  errors, but mixed with no-surplus hours (err_mean_2_8, err_mean_2_29) or all midday hours (err_midday_2_8),
  where the surplus signal is diluted. Idea B: give C2 ADMIE's recent miss on surplus hours only.

NEW INPUTS (only data published before 12:00 on D-1: ADMIE's error is known up to day D-2)
  For a window of W days, D-2 back to D-(W+1), over hours where ADMIE's forecast surplus (res - load) > 0:
    sur_miss_per_mw_W = sum of ADMIE's error / sum of forecast surplus   (MW of miss per MW of surplus)
    sur_expected_W    = sur_miss_per_mw_W x this hour's forecast surplus (0 if no surplus this hour)
    sur_hours_W       = how many surplus hours were in the window (how much to trust the two above)
  Windows (candidates): 14, 30, 60 days. With fewer than 6 surplus hours in the window the first two are
  left empty (too noisy); the ratio is clipped to [-5, 5].

WHAT IT DOES
  Tuned C2 exactly as 70 (trees T27, Ridge alpha 100, same monthly walk-forward), with and without the new
  inputs of one window. Check: "none" rebuilt vs 70_predictions -> about 0 MW.
  The window is CHOSEN ON VALIDATION ONLY (Apr 2024 - Dec 2025). It replaces tuned C2 only if it beats it on
  validation by more than 2 MW AND the 36 day-block bootstrap says clearly better. Test (Jan-Oct 2026) and
  fresh (1 Nov - 8 Dec 2026) are looked at after, as checks only. Then: bias / MAE on surplus hours per year.

HOW TO READ IT (written before running)
  Hoped: in 2026 the C2 bias on surplus hours moves towards 0. On validation, small gain at best (ADMIE's
  surplus miss also changed 2024 -> 2025, so the input should help there too). In winter the windows are often
  empty, so 60 days may be steadier than 14.

Run:  python 88_c2_surplus_error_input.py            (about 10-15 minutes)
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
WINDOWS = [14, 30, 60]
MIN_HOURS = 6          # fewer surplus hours in the window -> the ratio is too noisy, left empty

m87 = load_script("87_c2_recency_weights.py")
m70, m36 = m87.m70, m87.m36
VALIDATION, YEARS_VAL, TEST, TOL_MW = m87.VALIDATION, m87.YEARS_VAL, m87.TEST, m87.TOL_MW
mae = m87.mae


def surplus_inputs(idx, W):
    """ADMIE's recent miss on surplus hours, days D-2 .. D-(W+1), per MW of surplus."""
    h = m36.read(m36.HOURLY_FILE)
    sur = h["res_fc"] - h["load_fc"]
    err = h["residual_fc"] - h["residual_actual"]
    k = (sur > 0) & err.notna()
    days = pd.date_range(h.index.normalize().min(), h.index.normalize().max(), freq="D")
    e_day = err[k].groupby(err[k].index.normalize()).sum().reindex(days, fill_value=0.0)
    s_day = sur[k].groupby(sur[k].index.normalize()).sum().reindex(days, fill_value=0.0)
    n_day = k[k].groupby(k[k].index.normalize()).size().reindex(days, fill_value=0).astype(float)
    # window ending at D-2: rolling sum over W days, then shifted by 2 days
    e_w = e_day.rolling(W, min_periods=1).sum().shift(2)
    s_w = s_day.rolling(W, min_periods=1).sum().shift(2)
    n_w = n_day.rolling(W, min_periods=1).sum().shift(2)
    ratio = (e_w / s_w.where((s_w > 0) & (n_w >= MIN_HOURS))).clip(-5, 5)
    day = idx.normalize()
    out = pd.DataFrame(index=idx)
    out[f"sur_miss_per_mw_{W}"] = ratio.reindex(day).to_numpy()
    out[f"sur_hours_{W}"] = n_w.reindex(day).to_numpy()
    this_sur = sur.reindex(idx).clip(lower=0).to_numpy()
    out[f"sur_expected_{W}"] = out[f"sur_miss_per_mw_{W}"].to_numpy() * this_sur
    return out


def main():
    ap = argparse.ArgumentParser(description="Tuned C2 + ADMIE's recent miss on surplus hours; window chosen on validation.")
    ap.add_argument("--fresh-end", default="2026-12-08", help="last day of the fresh check")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end)
    last_month = pd.Timestamp(args.fresh_end).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    rng = np.random.default_rng(88)
    pd.set_option("display.width", 220)

    X, y, adm = m70.c2_inputs()
    print(f"C2 inputs: {X.shape[1]} columns")
    cands = {"none (tuned C2)": X}
    for W in WINDOWS:
        cands[f"+ surplus miss, {W} days"] = pd.concat([X, surplus_inputs(X.index, W)], axis=1)
    P = {}
    for k, XX in cands.items():
        t0 = time.time()
        P[k] = m87.c2(XX, y, adm, None, VALIDATION[0], last_month)
        print(f"  {k:<28} done in {time.time() - t0:4.0f} s, validation MAE {mae(P[k], y, VALIDATION):6.1f}")
    P = pd.DataFrame(P)
    base = "none (tuned C2)"

    # ---------------- 1. check
    ref = m36.read(RESULTS / "70_predictions.csv.gz")["C2 tuned"]
    chk = pd.concat({"ref": ref, "here": P[base]}, axis=1).dropna()
    print(f"\n1. Check: tuned C2 rebuilt here vs 70_predictions, mean |difference| = "
          f"{(chk.ref - chk.here).abs().mean():.2f} MW (should be about 0)")
    s = surplus_inputs(X.index, 30)
    print(f"   new input, 30 days: empty (no surplus hours in window) on {s['sur_miss_per_mw_30'].isna().mean():.0%} of hours; "
          f"median miss per MW of surplus {s['sur_miss_per_mw_30'].median():.2f}")

    # ---------------- 2. validation
    V = pd.DataFrame({"MAE validation": {k: mae(P[k], y, VALIDATION) for k in P}} |
                     {f"MAE {lab}": {k: mae(P[k], y, p) for k in P} for lab, p in YEARS_VAL})
    V["vs tuned C2"] = V["MAE validation"] - V.loc[base, "MAE validation"]
    V.to_csv(RESULTS / "88_validation.csv")
    print("\n2. VALIDATION (Apr 2024 - Dec 2025), MAE in MW. The window is chosen here only:")
    print(V.round(1).to_string())
    best = V["MAE validation"].idxmin()
    print(f"   best on validation: {best}")

    # ---------------- 3. rule + checks
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST), ("FRESH", fresh)]
    FT = pd.DataFrame({pn: {k: mae(P[k], y, p) for k in P} for pn, p in periods})
    FT.to_csv(RESULTS / "88_final.csv")
    rows = []
    for k in P:
        if k == base:
            continue
        for pn, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(P[k], p), in_period(P[base], p), in_period(y, p), rng)
            rows.append({"candidate": k, "period": pn, "diff vs tuned C2": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "88_compare.csv", index=False)
    print("\n3. MAE (MW) by period:")
    print(FT.round(1).to_string())
    print("\n   Differences vs tuned C2, 95% day-block bootstrap (negative = with the new input is better):")
    print(C.round(1).to_string(index=False))
    if best == base:
        print("\n   -> No window beats tuned C2 on validation: tuned C2 STAYS.")
    else:
        v = C[(C.candidate == best) & (C.period == "VALIDATION")].iloc[0]
        ok = v["diff vs tuned C2"] < -TOL_MW and v["verdict"] == "clearly BETTER"
        print(f"\n   -> {best}: {v['diff vs tuned C2']:+.1f} MW on validation, {v['verdict']}. "
              + ("It REPLACES tuned C2." if ok else "Tuned C2 STAYS (needs > 2 MW and clearly better on validation)."))

    # ---------------- 4. surplus hours, description
    h = m36.read(m36.HOURLY_FILE)
    sur = (h["res_fc"] - h["load_fc"]).reindex(P.index)
    masks = [("surplus 1,500-3,000", ((sur > 1500) & (sur <= 3000)).to_numpy()), ("all surplus", (sur > 0).to_numpy())]
    rows = []
    for yr in [2024, 2025, 2026]:
        k = (P.index.year == yr) & (P.index.month <= 10)
        for lab, msk in masks:
            sel = k & msk
            yy = y.reindex(P.index)[sel]
            for c in P:
                e = P[c][sel] - yy
                rows.append({"year": f"{yr}" + (" (Apr-Oct)" if yr == 2024 else " (Jan-Oct)"), "hours": lab,
                             "model": c, "n": int(e.notna().sum()), "MAE": e.abs().mean(), "bias": e.mean()})
    B = pd.DataFrame(rows)
    B.to_csv(RESULTS / "88_surplus_bias.csv", index=False)
    print("\n4. Surplus hours, same months each year (MW; bias = forecast - actual):")
    for lab, _ in masks:
        t = B[B.hours == lab].pivot(index="model", columns="year", values=["MAE", "bias"])
        print(f"\n   {lab}:")
        print(t.round(0).to_string())

    P.assign(actual=y.reindex(P.index)).to_csv(RESULTS / "88_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\88_*.csv and results\\88_predictions.csv.gz")


if __name__ == "__main__":
    main()
