r"""
103_c2_downweight_2025.py  -  DIAGNOSTIC: does the 2026 over-correction come from learning a bad 2025?
------------------------------------------------------------------------------------------------------
Needs   : the inputs of C2 (as 70 / 87); results\70_predictions.csv.gz for the check
Writes  : results\103_mae.csv, results\103_compare.csv, results\103_surplus_bias.csv,
          results\103_predictions.csv.gz

WHY
  102 showed that on deep surplus hours (1,500-3,000 MW) ADMIE's miss was 1,607 MW in 2024, 2,071 in
  2025 and 1,502 in 2026 (Jan-Sep): 2025 was clearly worse than 2024, and 2026 is not clearly different
  from 2024. Before 2026, 270 of the 333 deep training hours are from 2025. Hypothesis: tuned C2 learned
  the oversized 2025 correction and kept applying it in 2026 (band bias +372 MW in 2026, Jan-Oct).
  87 tried the opposite (recent months count MORE, so 2025 counts more) and the bias stayed above +328.

WHAT IT DOES
  Tuned C2 exactly as 70 / 87 (trees T27, Ridge alpha 100, average, monthly walk-forward, same inputs).
  One change: every training hour from calendar year 2025 gets weight w; all other hours get weight 1.
  w = 1 (= tuned C2), 0.5, 0.25, 0 (2025 left out). Only the months of 2026 are forecast.
  1. Check: w = 1 rebuilt here vs 70_predictions over 2026 -> about 0 MW.
  2. MAE in 2026: test (Jan-Oct), fresh (1 Nov - 8 Dec), and by kind of hour; day-block bootstrap vs w = 1.
  3. Bias and MAE on the 1,500-3,000 band, all surplus hours and no-surplus hours, Jan-Oct 2026.

THIS IS A DIAGNOSTIC, NOT A CANDIDATE
  Which year to down-weight is known only after seeing 2026. Nobody could have chosen it in January 2026,
  so whatever it scores on 2026, it is NOT a model we can present or choose. It only tests the hypothesis.

HOW TO READ IT (written before running)
  Hypothesis supported : the 2026 band bias falls clearly as w falls (for example from +372 towards +200
                         or lower) and no-surplus hours do not get clearly worse.
  Hypothesis rejected  : the band bias barely moves (as in 87, where it stayed above +328)  -> the over-
                         correction is not about 2025's weight; the explanation stays with 88 (C2 does not
                         see ADMIE's recent miss on surplus hours).
  Side effect to watch : w = 0 also drops a whole recent year of normal hours; if no-surplus hours get
                         clearly worse, prefer reading w = 0.5 and 0.25.

Run:  python 103_c2_downweight_2025.py            (about 3-5 minutes)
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
TEST = ("2026-01-01", "2026-10-31")
TREES = dict(learning_rate=0.08, max_iter=700, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=0.0)
ALPHA = 100
WEIGHTS_2025 = [1.0, 0.5, 0.25, 0.0]

m70 = load_script("70_tune_c2.py")
m36 = m70.m36


def name(w):
    return "w2025 = 1 (tuned C2)" if w == 1.0 else f"w2025 = {w:g}"


def wf_year_weighted(X, y, adm, make, fill_median, first, last, w2025, ridge_model):
    """70/87's walk-forward on ADMIE's gap; training hours of 2025 get weight w2025, all others 1."""
    idx, target, out = X.index, y - adm, []
    for m in pd.date_range(first, last, freq="MS"):
        tr = (idx < m) & y.notna().to_numpy() & adm.notna().to_numpy()
        te = (idx >= m) & (idx < m + pd.offsets.MonthBegin(1))
        Xtr, Xte = X[tr], X[te]
        if fill_median:
            med = Xtr.median()
            Xtr, Xte = Xtr.fillna(med).fillna(0), Xte.fillna(med).fillna(0)
        mdl = make()
        if w2025 == 1.0:
            mdl.fit(Xtr, target[tr])
        else:
            w = np.where(idx[tr].year == 2025, w2025, 1.0)
            keep = w > 0                      # weight 0 = leave the hour out
            if ridge_model:
                mdl.fit(Xtr[keep], target[tr][keep], ridge__sample_weight=w[keep])
            else:
                mdl.fit(Xtr[keep], target[tr][keep], sample_weight=w[keep])
        out.append(pd.Series(mdl.predict(Xte) + adm[te].to_numpy(), idx[te]))
    return pd.concat(out)


def c2(X, y, adm, w2025, first, last):
    t = wf_year_weighted(X, y, adm, lambda: HistGradientBoostingRegressor(loss="absolute_error", random_state=0,
                                                                          **TREES),
                         False, first, last, w2025, False)
    r = wf_year_weighted(X, y, adm, lambda: make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)),
                         True, first, last, w2025, True)
    return (t + r) / 2


def mae(f, y, period):
    return (in_period(f, period) - in_period(y, period)).dropna().abs().mean()


def main():
    ap = argparse.ArgumentParser(description="Diagnostic: tuned C2 with 2025 down-weighted, 2026 only.")
    ap.add_argument("--fresh-end", default="2026-12-08", help="last day of the fresh check")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end)
    last_month = pd.Timestamp(args.fresh_end).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    rng = np.random.default_rng(103)
    pd.set_option("display.width", 220)

    X, y, adm = m70.c2_inputs()
    print(f"C2 inputs: {X.shape[1]} columns; forecasting {TEST[0][:7]} -> {last_month[:7]}")
    P = {}
    for w in WEIGHTS_2025:
        t0 = time.time()
        P[name(w)] = c2(X, y, adm, w, TEST[0], last_month)
        print(f"  {name(w):<22} done in {time.time() - t0:4.0f} s, test MAE {mae(P[name(w)], y, TEST):6.1f}")
    P = pd.DataFrame(P)
    base = name(1.0)

    # ---------------- 1. check
    ref = m36.read(RESULTS / "70_predictions.csv.gz")["C2 tuned"]
    chk = pd.concat({"ref": ref, "here": P[base]}, axis=1).dropna()
    print(f"\n1. Check: tuned C2 rebuilt here vs 70_predictions (2026), mean |difference| = "
          f"{(chk.ref - chk.here).abs().mean():.2f} MW (should be about 0)")

    # ---------------- 2. MAE and differences
    h = m36.read(m36.HOURLY_FILE)
    sur = (h["res_fc"] - h["load_fc"]).reindex(P.index)
    kinds = {"all hours": np.ones(len(P), bool), "no surplus": (sur <= 0).to_numpy(),
             "all surplus": (sur > 0).to_numpy(), "surplus 1,500-3,000": ((sur > 1500) & (sur <= 3000)).to_numpy()}
    periods = [("TEST", TEST), ("FRESH", fresh)]
    M = pd.DataFrame({pn: {k: mae(P[k], y, p) for k in P} for pn, p in periods})
    M.to_csv(RESULTS / "103_mae.csv")
    print("\n2. MAE (MW) in 2026. DIAGNOSTIC ONLY, not a model choice:")
    print(M.round(1).to_string())
    rows = []
    for k in P:
        if k == base:
            continue
        for pn, p in periods:
            for kind, msk in kinds.items():
                sel = pd.Series(msk, P.index)
                a, b = P[k][sel], P[base][sel]
                if in_period(a, p).notna().sum() < 48:
                    continue
                d, lo, hi, v = m36.boot_diff(in_period(a, p), in_period(b, p), in_period(y, p), rng)
                rows.append({"variant": k, "period": pn, "hours": kind, "diff vs w=1": d,
                             "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "103_compare.csv", index=False)
    print("\n   Differences vs w2025 = 1, 95% day-block bootstrap (negative = down-weighting 2025 is better):")
    print(C.round(1).to_string(index=False))

    # ---------------- 3. bias by kind of hour, Jan-Oct 2026
    k = (P.index.year == 2026) & (P.index.month <= 10)
    yy = y.reindex(P.index)
    rows = []
    for kind, msk in kinds.items():
        sel = k & msk
        for c in P:
            e = P[c][sel] - yy[sel]
            rows.append({"hours": kind, "model": c, "n": int(e.notna().sum()), "MAE": e.abs().mean(),
                         "bias": e.mean()})
    B = pd.DataFrame(rows)
    B.to_csv(RESULTS / "103_surplus_bias.csv", index=False)
    print("\n3. Jan-Oct 2026 by kind of hour (MW; bias = forecast - actual):")
    print(B.pivot(index="model", columns="hours", values=["MAE", "bias"]).round(0).to_string())

    P.assign(actual=yy).to_csv(RESULTS / "103_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\103_*.csv and results\\103_predictions.csv.gz")


if __name__ == "__main__":
    main()
