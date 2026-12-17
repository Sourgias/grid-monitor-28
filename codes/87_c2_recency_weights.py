r"""
87_c2_recency_weights.py  -  tuned C2 with more weight on recent months (half-life), chosen on validation only
--------------------------------------------------------------------------------------------------------------
Needs   : the inputs of C2 (as 53 / 70); results\70_predictions.csv.gz for the check
Writes  : results\87_validation.csv, results\87_final.csv, results\87_compare.csv, results\87_surplus_bias.csv,
          results\87_predictions.csv.gz

WHY
  On surplus hours tuned C2 goes from too low to too high in 2026 (bias, band 1,500-3,000 MW: -288 in 2025,
  +372 in 2026, Jan-Oct): it learned ADMIE's large 2025 miss and keeps correcting for it after ADMIE's miss
  shrank. Idea A (17 Dec): at each monthly retrain, recent months count more, so an old miss is forgotten faster.

WHAT IT DOES
  Tuned C2 exactly as 70 (trees T27: learning rate 0.08, 700 iterations, 63 leaves, 100 per leaf, L2 0;
  Ridge alpha 100; average of the two; same monthly walk-forward, same inputs). One change: every training
  hour gets weight 0.5 ** (age / half-life), age = time from that hour to the first day of the month being
  forecast. Half-lives: none (= tuned C2 of 70), 3, 6, 12, 24 months.
  1. Check: "none" rebuilt here vs 70_predictions -> about 0 MW.
  2. VALIDATION (Apr 2024 - Dec 2025) MAE of each half-life, also per year. The half-life is CHOSEN HERE ONLY.
  3. Rule (as always): it replaces tuned C2 only if it beats it on VALIDATION by more than 2 MW AND the
     day-block bootstrap of 36 says clearly better. Test (Jan-Oct 2026) and fresh (1 Nov - 8 Dec 2026)
     are looked at after, as checks only.
  4. Description: bias and MAE on surplus hours of 1,500-3,000 MW per year, for every half-life.

HOW TO READ IT (written before running)
  Expected: little or no gain on validation (ADMIE also changed 2024 -> 2025, so maybe a small gain), and
  in 2026 the C2 bias on surplus hours closer to 0. Short half-lives may lose in early spring (winter months
  have few surplus hours to learn from).

Run:  python 87_c2_recency_weights.py            (about 5-10 minutes)
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paths import PROJECT_DIR
from common import in_period, load_script

warnings.filterwarnings("ignore")

RESULTS = PROJECT_DIR / "results"
VALIDATION = ("2024-04-01", "2025-12-31")
YEARS_VAL = [("2024 (Apr-Dec)", ("2024-04-01", "2024-12-31")), ("2025", ("2025-01-01", "2025-12-31"))]
TEST = ("2026-01-01", "2026-10-31")
TOL_MW = 2.0
TREES = dict(learning_rate=0.08, max_iter=700, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=0.0)
ALPHA = 100
HALF_LIVES = [None, 3, 6, 12, 24]
DAYS_PER_MONTH = 30.44

m70 = load_script("70_tune_c2.py")
m36 = m70.m36


def name(hl):
    return "none (tuned C2)" if hl is None else f"half-life {hl} months"


def wf_weighted(X, y, adm, make, fill_median, first, last, half_life, ridge_model):
    """70/53's walk-forward on ADMIE's gap, with optional recency weights on the training hours."""
    idx, target, out = X.index, y - adm, []
    for m in pd.date_range(first, last, freq="MS"):
        tr = (idx < m) & y.notna().to_numpy() & adm.notna().to_numpy()
        te = (idx >= m) & (idx < m + pd.offsets.MonthBegin(1))
        Xtr, Xte = X[tr], X[te]
        if fill_median:
            med = Xtr.median()
            Xtr, Xte = Xtr.fillna(med).fillna(0), Xte.fillna(med).fillna(0)
        mdl = make()
        if half_life is None:
            mdl.fit(Xtr, target[tr])
        else:
            age = (m - idx[tr]).total_seconds().to_numpy() / 86400.0
            w = 0.5 ** (age / (half_life * DAYS_PER_MONTH))
            if ridge_model:
                mdl.fit(Xtr, target[tr], ridge__sample_weight=w)
            else:
                mdl.fit(Xtr, target[tr], sample_weight=w)
        out.append(pd.Series(mdl.predict(Xte) + adm[te].to_numpy(), idx[te]))
    return pd.concat(out)


def c2(X, y, adm, half_life, first, last):
    t = wf_weighted(X, y, adm, lambda: HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **TREES),
                    False, first, last, half_life, False)
    r = wf_weighted(X, y, adm, lambda: make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)),
                    True, first, last, half_life, True)
    return (t + r) / 2


def mae(f, y, period):
    return (in_period(f, period) - in_period(y, period)).dropna().abs().mean()


def main():
    ap = argparse.ArgumentParser(description="Tuned C2 with recency weights; half-life chosen on validation only.")
    ap.add_argument("--fresh-end", default="2026-12-08", help="last day of the fresh check")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end)
    last_month = pd.Timestamp(args.fresh_end).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    rng = np.random.default_rng(87)
    pd.set_option("display.width", 220)

    X, y, adm = m70.c2_inputs()
    print(f"C2 inputs: {X.shape[1]} columns")
    P = {}
    for hl in HALF_LIVES:
        t0 = time.time()
        P[name(hl)] = c2(X, y, adm, hl, VALIDATION[0], last_month)
        print(f"  {name(hl):<24} done in {time.time() - t0:4.0f} s, validation MAE {mae(P[name(hl)], y, VALIDATION):6.1f}")
    P = pd.DataFrame(P)
    base = name(None)

    # ---------------- 1. check
    ref = m36.read(RESULTS / "70_predictions.csv.gz")["C2 tuned"]
    chk = pd.concat({"ref": ref, "here": P[base]}, axis=1).dropna()
    print(f"\n1. Check: tuned C2 rebuilt here vs 70_predictions, mean |difference| = "
          f"{(chk.ref - chk.here).abs().mean():.2f} MW (should be about 0)")

    # ---------------- 2. validation
    V = pd.DataFrame({"MAE validation": {k: mae(P[k], y, VALIDATION) for k in P}} |
                     {f"MAE {lab}": {k: mae(P[k], y, p) for k in P} for lab, p in YEARS_VAL})
    V["vs tuned C2"] = V["MAE validation"] - V.loc[base, "MAE validation"]
    V.to_csv(RESULTS / "87_validation.csv")
    print("\n2. VALIDATION (Apr 2024 - Dec 2025), MAE in MW. The half-life is chosen here only:")
    print(V.round(1).to_string())
    best = V["MAE validation"].idxmin()
    print(f"   best on validation: {best}")

    # ---------------- 3. rule + checks
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST), ("FRESH", fresh)]
    FT = pd.DataFrame({pn: {k: mae(P[k], y, p) for k in P} for pn, p in periods})
    FT.to_csv(RESULTS / "87_final.csv")
    rows = []
    for k in P:
        if k == base:
            continue
        for pn, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(P[k], p), in_period(P[base], p), in_period(y, p), rng)
            rows.append({"candidate": k, "period": pn, "diff vs tuned C2": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "87_compare.csv", index=False)
    print("\n3. MAE (MW) by period:")
    print(FT.round(1).to_string())
    print("\n   Differences vs tuned C2, 95% day-block bootstrap (negative = weighted is better):")
    print(C.round(1).to_string(index=False))
    if best == base:
        print("\n   -> No half-life beats tuned C2 on validation: tuned C2 STAYS.")
    else:
        v = C[(C.candidate == best) & (C.period == "VALIDATION")].iloc[0]
        ok = v["diff vs tuned C2"] < -TOL_MW and v["verdict"] == "clearly BETTER"
        print(f"\n   -> {best}: {v['diff vs tuned C2']:+.1f} MW on validation, {v['verdict']}. "
              + ("It REPLACES tuned C2." if ok else "Tuned C2 STAYS (needs > 2 MW and clearly better on validation)."))

    # ---------------- 4. surplus hours, description
    h = m36.read(m36.HOURLY_FILE)
    sur = (h["res_fc"] - h["load_fc"]).reindex(P.index)
    band = ((sur > 1500) & (sur <= 3000)).to_numpy()
    allsur = (sur > 0).to_numpy()
    rows = []
    for yr in [2024, 2025, 2026]:
        k = (P.index.year == yr) & (P.index.month <= 10)
        for lab, msk in [("surplus 1,500-3,000", band), ("all surplus", allsur)]:
            sel = k & msk
            yy = y.reindex(P.index)[sel]
            for c in P:
                e = P[c][sel] - yy
                rows.append({"year": f"{yr}" + (" (Apr-Oct)" if yr == 2024 else " (Jan-Oct)"), "hours": lab,
                             "model": c, "n": int(e.notna().sum()), "MAE": e.abs().mean(), "bias": e.mean()})
    B = pd.DataFrame(rows)
    B.to_csv(RESULTS / "87_surplus_bias.csv", index=False)
    print("\n4. Surplus hours, same months each year (MW; bias = forecast - actual):")
    for lab in ["surplus 1,500-3,000", "all surplus"]:
        t = B[B.hours == lab].pivot(index="model", columns="year", values=["MAE", "bias"])
        print(f"\n   {lab}:")
        print(t.round(0).to_string())

    P.assign(actual=y.reindex(P.index)).to_csv(RESULTS / "87_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\87_*.csv and results\\87_predictions.csv.gz")


if __name__ == "__main__":
    main()
