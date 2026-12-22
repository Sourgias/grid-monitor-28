r"""
104_c2_similarity_weights.py  -  tuned C2 where past months count more when ADMIE behaved then as it does now
------------------------------------------------------------------------------------------------------------
Needs   : the inputs of C2 (as 70 / 87 / 103); prepared hourly table (31) for the surplus;
          results\70_predictions.csv.gz for the check
Writes  : results\104_validation.csv, results\104_final.csv, results\104_compare.csv,
          results\104_surplus_bias.csv, results\104_weight_by_year.csv, results\104_predictions.csv.gz

WHY
  103 (a diagnostic) showed that less weight on 2025 cuts the 2026 over-correction of tuned C2 by about
  half. But "down-weight 2025" was chosen after seeing 2026. This script asks the same question with a rule
  that could have run in real time: weight each past month by how much ADMIE's miss on surplus hours THEN
  looks like ADMIE's miss on surplus hours RECENTLY. No year is named; the rule is the same every month.

WHAT IT DOES
  Tuned C2 exactly as 70 (trees T27, Ridge alpha 100, average, monthly walk-forward, same 71 inputs).
  Miss ratio of a period = sum of ADMIE's net-load error / sum of surplus, over that period's surplus hours
  (error = ADMIE forecast - actual; surplus = ADMIE's RES forecast - ADMIE's demand forecast > 0).
  At each monthly retrain (first day m of the month being forecast):
    recent ratio  = miss ratio over the L days that end 2 days before m (what is known at noon of m - 1).
    month ratio   = miss ratio of each calendar month in the training data.
    weight        = exp(-|month ratio - recent ratio| / tau), scaled so the most similar month gets 1,
                    never below 0.05.
  Only surplus hours are weighted; all other training hours keep weight 1 (calm hours are not the question).
  A month with fewer than 24 surplus hours, or a recent window with fewer than 24, gets no signal:
  weight 1 (so in winter the rule falls back to plain tuned C2).
  Settings: L = 30 or 60 days, tau = 0.15 or 0.40, plus "none" (= tuned C2).
  1. Check: "none" rebuilt here vs 70_predictions -> about 0 MW.
  2. VALIDATION (Apr 2024 - Dec 2025): MAE of every setting. The setting is CHOSEN HERE ONLY.
  3. Rule: it replaces tuned C2 only if it beats it on validation by more than 2 MW AND the day-block
     bootstrap of 36 says clearly better. Test (Jan-Oct 2026) and fresh (1 Nov - 8 Dec) are checks only.
  4. Description: C2 bias in band 1,500-3,000 per year; and the average weight the rule gave to each
     training year when forecasting 2026 (does it down-weight 2025 by itself, and from when?).

HOW TO READ IT (written before running)
  Expected: little or no gain on validation (2024-25 has few deep hours and ADMIE moved 2024 -> 2025, so
  the rule then favours 2025, which was right at the time). In 2026, if ADMIE's recent miss moves back
  towards 2024's, the rule should give 2025 less weight from about June 2026 and cut the band bias.
  Caution: the idea came from analysing 2026 (as 88), so any test gain counts for less. The real judge is
  the new months after 8 Dec 2026.

Run:  python 104_c2_similarity_weights.py            (about 8-12 minutes)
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
SETTINGS = [None, (30, 0.15), (30, 0.40), (60, 0.15), (60, 0.40)]   # (L days, tau)
MIN_HOURS = 24
FLOOR = 0.05
LAG_DAYS = 2

m70 = load_script("70_tune_c2.py")
m36 = m70.m36


def name(s):
    return "none (tuned C2)" if s is None else f"L {s[0]} d, tau {s[1]:.2f}"


def miss_ratio(err, sur):
    """sum of error / sum of surplus over surplus hours; NaN if fewer than MIN_HOURS."""
    k = (sur > 0) & err.notna()
    if k.sum() < MIN_HOURS:
        return np.nan
    return err[k].sum() / sur[k].sum()


def month_ratios(err, sur):
    out = {}
    for p, idx in err.groupby(err.index.to_period("M")).groups.items():
        out[p] = miss_ratio(err.loc[idx], sur.loc[idx])
    return pd.Series(out)


def weights_for(m, train_idx, err, sur, mr, setting):
    """Similarity weight of every training hour when forecasting month m."""
    if setting is None:
        return None
    L, tau = setting
    end = m - pd.Timedelta(days=LAG_DAYS)
    win = (err.index >= end - pd.Timedelta(days=L)) & (err.index < end)
    r_now = miss_ratio(err[win], sur[win])
    if np.isnan(r_now):
        return np.ones(len(train_idx))
    per_month = mr[mr.index < m.to_period("M")]
    w_month = np.exp(-(per_month - r_now).abs() / tau)
    w_month = (w_month / w_month.max()).clip(lower=FLOOR).fillna(1.0)   # the most similar month gets 1
    w = w_month.reindex(train_idx.to_period("M")).fillna(1.0).to_numpy()
    return np.where(sur.reindex(train_idx).fillna(0).to_numpy() > 0, w, 1.0)   # only surplus hours are weighted


def wf(X, y, adm, make, fill_median, first, last, setting, ridge_model, err, sur, mr, log=None):
    idx, target, out = X.index, y - adm, []
    for m in pd.date_range(first, last, freq="MS"):
        tr = (idx < m) & y.notna().to_numpy() & adm.notna().to_numpy()
        te = (idx >= m) & (idx < m + pd.offsets.MonthBegin(1))
        Xtr, Xte = X[tr], X[te]
        if fill_median:
            med = Xtr.median()
            Xtr, Xte = Xtr.fillna(med).fillna(0), Xte.fillna(med).fillna(0)
        mdl = make()
        w = weights_for(m, idx[tr], err, sur, mr, setting)
        if w is None:
            mdl.fit(Xtr, target[tr])
        else:
            if log is not None:
                yrs = idx[tr].year
                sp = sur.reindex(idx[tr]).fillna(0).to_numpy() > 0
                for yr in sorted(set(yrs)):
                    k = (yrs == yr) & sp
                    if k.any():
                        log.append({"forecast month": m.strftime("%Y-%m"), "train year": yr,
                                    "mean weight": float(w[k].mean())})
            if ridge_model:
                mdl.fit(Xtr, target[tr], ridge__sample_weight=w)
            else:
                mdl.fit(Xtr, target[tr], sample_weight=w)
        out.append(pd.Series(mdl.predict(Xte) + adm[te].to_numpy(), idx[te]))
    return pd.concat(out)


def c2(X, y, adm, setting, first, last, err, sur, mr, log=None):
    t = wf(X, y, adm, lambda: HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **TREES),
           False, first, last, setting, False, err, sur, mr, log)
    r = wf(X, y, adm, lambda: make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)),
           True, first, last, setting, True, err, sur, mr)
    return (t + r) / 2


def mae(f, y, period):
    return (in_period(f, period) - in_period(y, period)).dropna().abs().mean()


def main():
    ap = argparse.ArgumentParser(description="Tuned C2 with similarity weights; setting chosen on validation only.")
    ap.add_argument("--fresh-end", default="2026-12-08", help="last day of the fresh check")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end)
    last_month = pd.Timestamp(args.fresh_end).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    rng = np.random.default_rng(104)
    pd.set_option("display.width", 220)

    X, y, adm = m70.c2_inputs()
    h = m36.read(m36.HOURLY_FILE)
    sur = (h["res_fc"] - h["load_fc"]).reindex(X.index)
    err = (adm - y).reindex(X.index)
    mr = month_ratios(err, sur)
    print(f"C2 inputs: {X.shape[1]} columns. Monthly miss ratio has a value for {mr.notna().sum()} of {len(mr)} months.")

    P, logs = {}, {}
    for s in SETTINGS:
        t0 = time.time()
        logs[name(s)] = []
        P[name(s)] = c2(X, y, adm, s, VALIDATION[0], last_month, err, sur, mr, logs[name(s)])
        print(f"  {name(s):<22} done in {time.time() - t0:4.0f} s, validation MAE {mae(P[name(s)], y, VALIDATION):6.1f}")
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
    V.to_csv(RESULTS / "104_validation.csv")
    print("\n2. VALIDATION (Apr 2024 - Dec 2025), MAE in MW. The setting is chosen here only:")
    print(V.round(1).to_string())
    best = V["MAE validation"].idxmin()
    print(f"   best on validation: {best}")

    # ---------------- 3. rule + checks
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST), ("FRESH", fresh)]
    FT = pd.DataFrame({pn: {k: mae(P[k], y, p) for k in P} for pn, p in periods})
    FT.to_csv(RESULTS / "104_final.csv")
    rows = []
    for k in P:
        if k == base:
            continue
        for pn, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(P[k], p), in_period(P[base], p), in_period(y, p), rng)
            rows.append({"candidate": k, "period": pn, "diff vs tuned C2": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "104_compare.csv", index=False)
    print("\n3. MAE (MW) by period:")
    print(FT.round(1).to_string())
    print("\n   Differences vs tuned C2, 95% day-block bootstrap (negative = weighted is better):")
    print(C.round(1).to_string(index=False))
    if best == base:
        print("\n   -> No setting beats tuned C2 on validation: tuned C2 STAYS.")
    else:
        v = C[(C.candidate == best) & (C.period == "VALIDATION")].iloc[0]
        ok = v["diff vs tuned C2"] < -TOL_MW and v["verdict"] == "clearly BETTER"
        print(f"\n   -> {best}: {v['diff vs tuned C2']:+.1f} MW on validation, {v['verdict']}. "
              + ("It REPLACES tuned C2." if ok else "Tuned C2 STAYS (needs > 2 MW and clearly better on validation)."))

    # ---------------- 4a. band bias per year
    band = ((sur > 1500) & (sur <= 3000)).reindex(P.index).fillna(False).to_numpy()
    yy = y.reindex(P.index)
    rows = []
    for yr in [2024, 2025, 2026]:
        k = (P.index.year == yr) & (P.index.month <= 10) & band
        for c in P:
            e = P[c][k] - yy[k]
            rows.append({"year": f"{yr}" + (" (Apr-Oct)" if yr == 2024 else " (Jan-Oct)"), "model": c,
                         "n": int(e.notna().sum()), "MAE": e.abs().mean(), "bias": e.mean()})
    B = pd.DataFrame(rows)
    B.to_csv(RESULTS / "104_surplus_bias.csv", index=False)
    print("\n4a. Band 1,500-3,000, same months each year (MW; bias = forecast - actual):")
    print(B.pivot(index="model", columns="year", values=["MAE", "bias"]).round(0).to_string())

    # ---------------- 4b. what weight did each training year get? (trees half; Ridge uses the same weights)
    W = pd.concat([pd.DataFrame(v).assign(setting=k) for k, v in logs.items() if v], ignore_index=True)
    W.to_csv(RESULTS / "104_weight_by_year.csv", index=False)
    show = W[(W["forecast month"] >= "2025-01") & (W["train year"].isin([2024, 2025, 2026]))]
    print("\n4b. Mean training weight of SURPLUS hours by year, for each forecast month (1 = full weight):")
    for k in show.setting.unique():
        t = show[show.setting == k].pivot(index="forecast month", columns="train year", values="mean weight")
        print(f"\n   {k}:")
        print(t.round(2).to_string())

    P.assign(actual=yy).to_csv(RESULTS / "104_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\104_*.csv and results\\104_predictions.csv.gz")


if __name__ == "__main__":
    main()
