r"""
53_tune_2024_26.py  -  improve the corrected forecast for the curtailment years, honestly
------------------------------------------------------------------------------------------------------
Needs   : what 36 and 50 need (features, hourly, ERA5 raw, weather forecasts raw)
Writes  : results\53_choose.csv, results\53_confirm.csv, results\53_compare.csv,
          results\53_predictions.csv.gz

THE RULE (same as 2022 -> 2023 in script 36)
  CHOOSE  = April 2024 - December 2025: try the candidates here and pick one.
  CONFIRM = January - October 2026: looked at only once, at the end, to judge the pick.
  Every month is still forecast walk-forward (trained only on the months before it).
  A candidate replaces the baseline only if it wins on CHOOSE by more than CHOOSE_TOL_MW.

THE CANDIDATES (all start from ADMIE's forecast and learn its gap to the grid meters, as 36)
  C0 baseline        : calendar + holidays + ADMIE's forecasts + ADMIE's recent misses (= 36)
  C1 + curtailment   : C0 + hints that a lot of solar may be switched off tomorrow, all known at noon:
                         - ADMIE's forecast surplus (RES forecast - demand forecast) and its positive part
                         - same on days off (weekend / holiday), when demand is lowest
                         - the lowest forecast net load of tomorrow, and how many hours it is below 1,000 MW
                         - ADMIE's recent midday miss (11-15h, 2-8 days ago)
                         - how low midday net load went in the last week
  C2 C1 + weather    : C1 + tomorrow's real weather forecast per site, wind-power curve, daily summaries (from 50)
  C3 C1, recent      : C1 trained on the last TRAIN_DAYS days only
  C4 C1 with XGBoost : C1, with XGBoost trees instead of scikit-learn's (only if xgboost is installed)
  Each candidate = average of a Ridge regression and gradient-boosted trees (absolute error), as 36.
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

warnings.filterwarnings("ignore")

WF_START, WF_END = "2024-04-01", "2026-10-01"
CHOOSE = ("2024-04-01", "2025-12-31")
CONFIRM = ("2026-01-01", "2026-10-31")
CHOOSE_TOL_MW = 2.0
TRAIN_DAYS = 730
RESULTS = PROJECT_DIR / "results"


m36 = load_script("36_admie_error_model.py")
m50 = load_script("50_own_forecast.py")

try:
    from xgboost import XGBRegressor

    def xgb():
        return XGBRegressor(objective="reg:absoluteerror", n_estimators=700, learning_rate=0.05, max_depth=6,
                            min_child_weight=20, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                            random_state=0, n_jobs=-1)
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False


def curtailment_features(idx, F, A, h):
    day = idx.normalize()
    K = pd.DataFrame(index=idx)
    surplus = A["admie_res"] - A["admie_load"]                      # > 0: more RES forecast than demand
    K["fc_surplus"] = surplus
    K["fc_surplus_pos"] = surplus.clip(lower=0)
    off = ((F["weekend"] == 1) | (F["holiday"] == 1)).astype(int)
    K["offday_surplus_pos"] = off * K["fc_surplus_pos"]
    K["fc_res_share"] = A["admie_res"] / A["admie_load"].where(A["admie_load"] > 0)
    K["fc_day_min_net"] = A["admie"].groupby(day).transform("min")
    K["fc_day_hours_below_1000"] = (A["admie"] < 1000).groupby(day).transform("sum")
    err = h["residual_fc"] - h["residual_actual"]
    mid_err = err[(err.index.hour >= 11) & (err.index.hour <= 15)]
    me = mid_err.groupby(mid_err.index.normalize()).mean()
    K["err_midday_2_8"] = np.nanmean(np.column_stack([me.reindex(day - pd.Timedelta(days=k)).to_numpy()
                                                      for k in range(2, 9)]), axis=1)
    net = h["residual_actual"]
    mid = net[(net.index.hour >= 11) & (net.index.hour <= 15)]
    mm = mid.groupby(mid.index.normalize()).mean()
    K["actual_midday_min_2_8"] = np.nanmin(np.column_stack([mm.reindex(day - pd.Timedelta(days=k)).to_numpy()
                                                            for k in range(2, 9)]), axis=1)
    return K


def wf(X, y, adm, make, fill_median, window_days=None):
    """walk-forward on ADMIE's gap (y - adm), the prediction is ADMIE + predicted gap (as 36)"""
    idx, target, out = X.index, y - adm, []
    for m in pd.date_range(WF_START, WF_END, freq="MS"):
        tr = (idx < m) & y.notna().to_numpy() & adm.notna().to_numpy()
        if window_days:
            tr &= idx >= m - pd.Timedelta(days=window_days)
        te = (idx >= m) & (idx < m + pd.offsets.MonthBegin(1))
        Xtr, Xte = X[tr], X[te]
        if fill_median:
            med = Xtr.median()
            Xtr, Xte = Xtr.fillna(med).fillna(0), Xte.fillna(med).fillna(0)
        mdl = make().fit(Xtr, target[tr])
        out.append(pd.Series(mdl.predict(Xte) + adm[te].to_numpy(), idx[te]))
    return pd.concat(out)


def metrics(f, y):
    d = pd.DataFrame({"f": f, "y": y}).dropna()
    e = d["f"] - d["y"]
    return {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum(), "Bias": e.mean()}


def main():
    global WF_END
    ap = argparse.ArgumentParser(description="Candidates for 2024-26, chosen on CHOOSE, looked at on CONFIRM.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test from November 2026, e.g. 2026-12-09 "
                                                      "(needs the new months in 31, 33, 34 and 48 first)")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    if fresh:
        WF_END = pd.Timestamp(args.fresh_end).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    y, adm, F, A, W, P = m36.build_features()
    h = m36.read(m36.HOURLY_FILE)
    K = curtailment_features(y.index, F, A, h)
    V1, V2 = m50.build(y, F, P)
    WX = V2[[c for c in V2 if c not in V1 and c not in K and c not in F and c not in A]]
    print(f"inputs: baseline {F.shape[1] + A.shape[1]}, curtailment hints {K.shape[1]}, weather {WX.shape[1]}; "
          f"xgboost {'found' if HAVE_XGB else 'not installed (C4 skipped)'}")

    cands = {"C0 baseline (= 36)": ([F, A], m36.hgb_ae, None),
             "C1 + curtailment hints": ([F, A, K], m36.hgb_ae, None),
             "C2 + curtailment + weather": ([F, A, K, WX], m36.hgb_ae, None),
             "C3 + curtailment, last 2 years": ([F, A, K], m36.hgb_ae, TRAIN_DAYS)}
    if HAVE_XGB:
        cands["C4 + curtailment, XGBoost"] = ([F, A, K], xgb, None)
    m36.WF_START, m36.WF_END = WF_START, WF_END
    preds = {"ADMIE published": adm[adm.index >= pd.Timestamp(WF_START)],
             "ADMIE minus its usual offset": m36.wf_bias_corrected(y, adm)}
    for name, (parts, trees, win) in cands.items():
        X = pd.concat(parts, axis=1)
        X = X.loc[:, ~X.columns.duplicated()]
        t0 = time.time()
        r = wf(X, y, adm, m36.ridge, True, win)
        g = wf(X, y, adm, trees, False, win)
        preds[name] = (r + g) / 2
        print(f"  {name:<34} {time.time() - t0:5.0f} s")
    Pdf = pd.DataFrame(preds).dropna()
    yy = y.reindex(Pdf.index)
    Pdf.assign(actual=yy).to_csv(RESULTS / "53_predictions.csv.gz", compression="gzip")
    pd.set_option("display.width", 220)

    # ---------------- 1. CHOOSE (Apr 2024 - Dec 2025)
    ch = pd.DataFrame({k: metrics(m36.in_period(Pdf[k], CHOOSE), m36.in_period(yy, CHOOSE)) for k in Pdf}).T
    ch.to_csv(RESULTS / "53_choose.csv")
    print(f"\n1. CHOOSE {CHOOSE[0]} -> {CHOOSE[1]}:")
    print(ch.round(2).to_string())
    names = list(cands)
    base = names[0]
    best = min(names, key=lambda k: ch.loc[k, "MAE"])
    if best != base and ch.loc[base, "MAE"] - ch.loc[best, "MAE"] <= CHOOSE_TOL_MW:
        print(f"  {best} wins by only {ch.loc[base, 'MAE'] - ch.loc[best, 'MAE']:.1f} MW (<= {CHOOSE_TOL_MW}): keep the baseline")
        best = base
    print(f"  -> PICKED: {best}")

    # ---------------- 2. CONFIRM (Jan - Oct 2026), looked at once
    co = pd.DataFrame({k: metrics(m36.in_period(Pdf[k], CONFIRM), m36.in_period(yy, CONFIRM)) for k in Pdf}).T
    co.to_csv(RESULTS / "53_confirm.csv")
    print(f"\n2. CONFIRM {CONFIRM[0]} -> {CONFIRM[1]} (all shown; only the PICKED one counts):")
    print(co.round(2).to_string())
    periods = [("CHOOSE", CHOOSE), ("CONFIRM", CONFIRM)]
    if fresh:
        fr = pd.DataFrame({k: metrics(m36.in_period(Pdf[k], fresh), m36.in_period(yy, fresh)) for k in Pdf}).T
        fr.to_csv(RESULTS / "53_fresh.csv")
        print(f"\n3. FRESH {fresh[0]} -> {fresh[1]} (never looked at before: the honest test):")
        print(fr.round(2).to_string())
        periods.append(("FRESH", fresh))
    rows = []
    for other in [base, "ADMIE minus its usual offset", "ADMIE published"]:
        if other == best:
            continue
        for pname, p in periods:
            d, lo, hi, v = m36.boot_diff(m36.in_period(Pdf[best], p), m36.in_period(Pdf[other], p),
                                         m36.in_period(yy, p), rng)
            rows.append({"comparison": f"{best} vs {other}", "period": pname, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "53_compare.csv", index=False)
    print("\nDifferences in MAE (picked minus other; negative = picked is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    # where does the pick gain? MAE by hour of day on CONFIRM
    e = Pdf[[base, best]].sub(yy, axis=0).abs() if best != base else Pdf[[base]].sub(yy, axis=0).abs()
    e = m36.in_period(e, CONFIRM)
    print("\nMAE by hour of day, CONFIRM:")
    print(e.groupby(e.index.hour).mean().round(0).T.to_string())
    print("\nSaved results\\53_*.csv and results\\53_predictions.csv.gz")


if __name__ == "__main__":
    main()
