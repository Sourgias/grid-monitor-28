r"""
57_split_forecast.py  -  correct demand and RES separately, or net load in one go?
------------------------------------------------------------------------------------------------
Needs   : what 53 needs (features, hourly, ERA5 raw, weather forecasts raw)
Writes  : results\57_admie_parts.csv, results\57_scores.csv, results\57_compare.csv,
          results\57_parts.csv, results\57_by_hour.csv, results\57_predictions.csv.gz

THE QUESTION
  ADMIE publishes two forecasts: demand (load_fc) and wind+solar (res_fc). Its net load forecast is
  load_fc - res_fc. Our final model (C2 of 53) corrects that net forecast in one step. Here we also
  correct the two parts separately and subtract, and see which is better and WHERE ADMIE's error lives.

CANDIDATES (same walk-forward and Ridge + trees average as 53; same inputs C2 = calendar, ADMIE's
forecasts, its recent misses, curtailment hints, weather forecasts)
  N   one step   : the final model of 53: learns (net actual - ADMIE net)                  (reference)
  N+  one step + : N plus recent misses of each part (demand miss and RES miss, D-2, D-3, D-7, 2-8 days)
  S   split      : model L learns (demand actual - ADMIE demand), model R learns (RES actual - ADMIE RES),
                   both with the inputs of N+;  net = (ADMIE demand + L) - (ADMIE RES + R)
  NS  average    : (N+ + S) / 2

THE RULE (as 53/56): picked on CHOOSE (Apr 2024 - Dec 2025); a candidate replaces N only if it wins there
by more than 2 MW. CONFIRM (2026) is reported for all. 2026 was already seen in 53, so this is honest about
the choice but not as blind as 53's first look.

Note: in the hourly file  residual_actual = load_scada - res_scada  and  residual_fc = load_fc - res_fc
exactly, so the split and the one-step model predict the same quantity.
"""

import time
import warnings

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

warnings.filterwarnings("ignore")
RESULTS = PROJECT_DIR / "results"
TOL = 2.0

m53 = load_script("53_tune_2024_26.py")
m36, m50 = m53.m36, m53.m50


def part_misses(idx, h):
    """recent misses of each part, known at 12:00 of D-1 (meters reach D-2, as in 36)"""
    out = pd.DataFrame(index=idx)
    for name, act, fc in [("load", "load_scada", "load_fc"), ("res", "res_scada", "res_fc")]:
        e = (h[fc] - h[act]).groupby(level=0).mean()
        at = lambda k: e.reindex(idx - pd.Timedelta(days=k)).to_numpy()
        for k in (2, 3, 7):
            out[f"{name}_err_d{k}"] = at(k)
        out[f"{name}_err_mean_2_8"] = np.nanmean(np.column_stack([at(k) for k in range(2, 9)]), axis=1)
    return out


def ens(X, y, base):
    """walk-forward Ridge + trees on (y - base); returns base + predicted gap (53's wf)"""
    r = m53.wf(X, y, base, m36.ridge, True)
    g = m53.wf(X, y, base, m36.hgb_ae, False)
    return (r + g) / 2


def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    y, adm, F, A, W, P = m36.build_features()
    h = m36.read(m36.HOURLY_FILE)
    K = m53.curtailment_features(y.index, F, A, h)
    V1, V2 = m50.build(y, F, P)
    WX = V2[[c for c in V2 if c not in V1 and c not in K and c not in F and c not in A]]
    E = part_misses(y.index, h)
    H = h.groupby(level=0).mean().reindex(y.index)
    load_act, res_act, load_fc, res_fc = H["load_scada"], H["res_scada"], H["load_fc"], H["res_fc"]
    m36.WF_START, m36.WF_END = m53.WF_START, m53.WF_END

    def X_of(parts):
        X = pd.concat(parts, axis=1)
        return X.loc[:, ~X.columns.duplicated()]

    X_N, X_Np = X_of([F, A, K, WX]), X_of([F, A, K, WX, E])
    print(f"inputs: N {X_N.shape[1]}, N+/S {X_Np.shape[1]}")

    preds, parts = {"ADMIE published": adm[adm.index >= pd.Timestamp(m53.WF_START)]}, {}
    t0 = time.time()
    preds["N one step (= 53 C2)"] = ens(X_N, y, adm);                    print(f"  N   {time.time() - t0:5.0f} s")
    preds["N+ one step + part misses"] = ens(X_Np, y, adm);              print(f"  N+  {time.time() - t0:5.0f} s")
    parts["load"] = ens(X_Np, load_act, load_fc);                        print(f"  L   {time.time() - t0:5.0f} s")
    parts["res"] = ens(X_Np, res_act, res_fc);                           print(f"  R   {time.time() - t0:5.0f} s")
    preds["S split (demand - RES)"] = parts["load"] - parts["res"]
    preds["NS average of N+ and S"] = (preds["N+ one step + part misses"] + preds["S split (demand - RES)"]) / 2

    Pdf = pd.DataFrame(preds).dropna()
    yy = y.reindex(Pdf.index)
    Pdf.assign(actual=yy, load_corr=parts["load"].reindex(Pdf.index), res_corr=parts["res"].reindex(Pdf.index)
               ).to_csv(RESULTS / "57_predictions.csv.gz", compression="gzip")
    pd.set_option("display.width", 220)
    ix = Pdf.index

    # ---------------- 0. where does ADMIE's error live?
    el, er, en = (load_fc - load_act).reindex(ix), (res_fc - res_act).reindex(ix), (adm - y).reindex(ix)
    rows = []
    for pname, p in [("CHOOSE", m53.CHOOSE), ("CONFIRM", m53.CONFIRM)]:
        a, b, c = m36.in_period(el, p), m36.in_period(er, p), m36.in_period(en, p)
        rows.append({"period": pname, "MAE demand part": a.abs().mean(), "MAE RES part": b.abs().mean(),
                     "MAE net": c.abs().mean(), "bias demand": a.mean(), "bias RES": b.mean(), "bias net": c.mean(),
                     "corr(demand err, RES err)": np.corrcoef(a, b)[0, 1]})
    Z = pd.DataFrame(rows)
    Z.to_csv(RESULTS / "57_admie_parts.csv", index=False)
    print("\n0. ADMIE's error split into its two parts (forecast - actual, MW).")
    print("   net error = demand error - RES error, so a POSITIVE correlation means the two partly cancel:")
    print(Z.round(2).to_string(index=False))

    # ---------------- 1. scores
    rows = []
    for pname, p in [("CHOOSE", m53.CHOOSE), ("CONFIRM", m53.CONFIRM)]:
        for k in Pdf:
            rows.append({"period": pname, "forecast": k, **m53.metrics(m36.in_period(Pdf[k], p), m36.in_period(yy, p))})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "57_scores.csv", index=False)
    print("\n1. Net load scores (MW):")
    print(S.round(2).to_string(index=False))

    names = [k for k in Pdf if k != "ADMIE published"]
    ch = S[S.period == "CHOOSE"].set_index("forecast")["MAE"]
    ref = names[0]
    best = min(names, key=lambda k: ch[k])
    if best != ref and ch[ref] - ch[best] <= TOL:
        best = ref
    print(f"\n  -> PICKED on CHOOSE: {best}  (reference N {ch[ref]:.1f}, best {ch[min(names, key=lambda k: ch[k])]:.1f})")

    # ---------------- 2. bootstrap of the differences vs N
    comp = []
    for k in names[1:]:
        for pname, p in [("CHOOSE", m53.CHOOSE), ("CONFIRM", m53.CONFIRM)]:
            d, lo, hi, v = m36.boot_diff(m36.in_period(Pdf[k], p), m36.in_period(Pdf[ref], p), m36.in_period(yy, p), rng)
            comp.append({"comparison": f"{k} vs {ref}", "period": pname, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(comp)
    C.to_csv(RESULTS / "57_compare.csv", index=False)
    print("\n2. Differences in MAE (first minus N; negative = better than N), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    # ---------------- 3. how much each part was corrected
    rows = []
    for pname, p in [("CHOOSE", m53.CHOOSE), ("CONFIRM", m53.CONFIRM)]:
        for part, fc, act in [("demand", load_fc, load_act), ("RES", res_fc, res_act)]:
            a = m36.in_period(act.reindex(ix), p)
            rows.append({"period": pname, "part": part,
                         "MAE ADMIE": (m36.in_period(fc.reindex(ix), p) - a).abs().mean(),
                         "MAE corrected": (m36.in_period(parts["load" if part == "demand" else "res"].reindex(ix), p) - a).abs().mean()})
    Q = pd.DataFrame(rows)
    Q["gain"] = Q["MAE ADMIE"] - Q["MAE corrected"]
    Q.to_csv(RESULTS / "57_parts.csv", index=False)
    print("\n3. Each part on its own (MW): how much the split models fix ADMIE's demand and RES forecasts")
    print(Q.round(1).to_string(index=False))

    # ---------------- 4. by hour, whole period
    err = Pdf.sub(yy, axis=0).abs()
    err["ADMIE demand part"] = el.abs()
    err["ADMIE RES part"] = er.abs()
    bh = err.groupby(err.index.hour).mean()
    bh.index.name = "hour"
    bh.round(1).to_csv(RESULTS / "57_by_hour.csv")
    print("\n4. MAE by hour of day, whole period (MW):")
    print(bh.round(0).T.to_string())
    print("\nSaved results\\57_*.csv and results\\57_predictions.csv.gz")


if __name__ == "__main__":
    main()
