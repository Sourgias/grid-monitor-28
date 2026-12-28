r"""
110_yes_no_surplus.py  -  is it enough to know THAT renewables cover demand, instead of by how much?
----------------------------------------------------------------------------------------------------
Needs   : the inputs of C2 (as 70); results\108_predictions.csv.gz (hours of 89, Model 1, Model 2);
          results\71_predictions.csv.gz (L5)
Writes  : results\110_by_size.csv, results\110_scores.csv, results\110_compare.csv,
          results\110_predictions.csv.gz

WHY
  Idea (Giannis, 28 Dec 2026): once renewables cover demand, the extra MW are cut or exported, so 50 MW or
  4,000 MW too much should make little difference to the real net load. ADMIE's forecast does not know this.

PART 1, DESCRIPTION  Actual net load by size of ADMIE's forecast surplus, per year. If the idea is right the
  actual net load stops falling while ADMIE's forecast keeps falling.

PART 2, INSIDE C2  Tuned C2 exactly as 70 (trees T27, Ridge alpha 100, average, monthly walk-forward) with:
  base       : its 71 inputs (they already hold the surplus SIZE) = Model 1
  A yes/no   : base + surplus_yes (1 if ADMIE's renewables forecast is above its demand forecast)
  B + level  : A + the typical (median) actual net load of the surplus hours of the last 60 days (D-2 and
               older, at least 6 hours) and its distance from ADMIE's forecast (0 on other hours)
  C only y/n : surplus size REMOVED. ADMIE's net load is not allowed below 0 and its renewables not above
               its demand; the model learns the gap from that forecast; + surplus_yes
  D C + level: C + the level of B
  "Rule alone" is the level of B used directly as the forecast on surplus hours (Model 1 elsewhere).
  Each variant is also averaged 50/50 with L5, as Model 2 is.

RULES, SET BEFORE RUNNING
  The pick is made on VALIDATION only (Apr 2024 - Dec 2025). It would replace Model 1 only if it wins there
  by more than 2 MW AND the day-block bootstrap of 36 says clearly better. Even then it is a candidate for
  new months, not Model 1: the idea came after seeing 2026.

HOW TO READ IT (written before running)
  A helps nothing : expected, because trees can already split at surplus = 0.
  C close to base : the size adds little, so yes/no is enough.
  C clearly worse : the size does carry information the model uses.

Run:  python 110_yes_no_surplus.py            (CPU only; about 10-30 minutes)
"""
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
TREES = dict(learning_rate=0.08, max_iter=700, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=0.0)
ALPHA, WINDOW, MIN_HOURS = 100, 60, 6
PERIODS = [("validation", ("2024-04-01", "2025-12-31")), ("test 2026", ("2026-01-01", "2026-10-31")),
           ("fresh", ("2026-11-01", "2026-12-08"))]
BANDS = [(0, 500), (500, 1500), (1500, 3000), (3000, 5000), (5000, 1e9)]

m70 = load_script("70_tune_c2.py")
m36 = m70.m36


def level(idx, sur, y):
    """Median actual net load of the surplus hours in the WINDOW days that end with D-2."""
    q = y[(sur > 0) & y.notna()]
    out = {}
    for d in idx.normalize().unique():
        end = d - pd.Timedelta(days=1)
        w = q[(q.index >= end - pd.Timedelta(days=WINDOW)) & (q.index < end)]
        out[d] = w.median() if len(w) >= MIN_HOURS else np.nan
    return pd.Series(idx.normalize().map(out).astype(float), idx)


def without_size(X, adm):
    """The same inputs, but every MW of renewables above demand is ignored."""
    Z = X.copy()
    day = Z.index.normalize()
    Z["admie_res"] = np.minimum(Z["admie_res"], Z["admie_load"])
    Z["admie"] = Z["admie"].clip(lower=0)
    Z["fc_surplus"] = Z["fc_surplus"].clip(upper=0)
    Z["fc_res_share"] = Z["fc_res_share"].clip(upper=1)
    Z["fc_day_min_net"] = Z["admie"].groupby(day).transform("min")
    return Z.drop(columns=["fc_surplus_pos", "offday_surplus_pos"]), adm.clip(lower=0)


def c2(X, y, adm, first, last):
    m53 = m70.m53
    m53.WF_START, m53.WF_END = first, last
    t = m53.wf(X, y, adm, lambda: HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **TREES), False)
    r = m53.wf(X, y, adm, lambda: make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)), True)
    return (t + r) / 2


def main():
    pd.set_option("display.width", 220)
    X, y, adm = m70.c2_inputs()
    sur = X["admie_res"] - X["admie_load"]
    S = m36.read(RESULTS / "108_predictions.csv.gz")
    l5 = m36.read(RESULTS / "71_predictions.csv.gz")["L5 average of the top settings"].reindex(S.index)

    # ---------------- 1. actual net load by size of the surplus
    rows = []
    for yr in (2024, 2025, 2026):
        for lo, hi in BANDS:
            k = (sur.index.year == yr) & (sur > lo).to_numpy() & (sur <= hi).to_numpy() & y.notna().to_numpy()
            if k.sum() >= 20:
                rows.append({"year": yr, "surplus from": lo, "to": hi if hi < 1e9 else np.nan, "hours": int(k.sum()),
                             "ADMIE expects": adm[k].mean(), "actual": y[k].mean()})
    A = pd.DataFrame(rows)
    A.to_csv(RESULTS / "110_by_size.csv", index=False)
    print("1. Net load (MW) by size of ADMIE's forecast surplus:")
    print(A.round(0).to_string(index=False))

    # ---------------- 2. the variants
    yes = (sur > 0).astype(float)
    lev = level(X.index, sur, y)
    Z, adm0 = without_size(X, adm)
    XA = X.assign(surplus_yes=yes)
    XC = Z.assign(surplus_yes=yes)
    variants = {"base (= Model 1)": (X, adm), "A yes/no": (XA, adm),
                "B yes/no + level": (XA.assign(sur_level=lev, sur_level_gap=((lev - adm) * yes)), adm),
                "C only yes/no": (XC, adm0),
                "D only yes/no + level": (XC.assign(sur_level=lev, sur_level_gap=((lev - adm0) * yes)), adm0)}
    P = {}
    for k, (xx, aa) in variants.items():
        t0 = time.time()
        P[k] = c2(xx, y, aa, "2024-04-01", "2026-12-01").reindex(S.index)
        print(f"  {k:<24} {xx.shape[1]} inputs, {time.time() - t0:4.0f} s", flush=True)
    P = pd.DataFrame(P)
    m1, m2, yy = S["tuned C2 [Model 1]"], S["L5 + C2 [Model 2]"], S["actual"]
    s = sur.reindex(S.index)
    rule = lev.reindex(S.index)
    P["Rule alone"] = m1.where(~((s > 0) & rule.notna()), rule)
    print(f"Check: base rebuilt vs Model 1, mean |difference| = {(P['base (= Model 1)'] - m1).abs().mean():.2f} MW")
    base = "base (= Model 1)"
    B = pd.DataFrame({f"L5 + {k}": (l5 + P[k]) / 2 for k in P})
    al = pd.concat([P, B], axis=1)
    print(f"Hours: {len(al)}; missing: {int(al.isna().sum().sum())}")

    kinds = {"all": s > -1e9, "surplus": s > 0, "surplus > 1,500": s > 1500}
    T = pd.DataFrame({(kn, pn): {k: (in_period(al[k][q], p) - in_period(yy[q], p)).abs().mean() for k in al}
                      for kn, q in kinds.items() for pn, p in PERIODS})
    T.to_csv(RESULTS / "110_scores.csv")
    print("\n2. MAE (MW):")
    print(T.round(1).to_string())
    rng = np.random.default_rng(110)
    rows = []
    for k in al:
        ref = f"L5 + {base}" if k.startswith("L5") else base
        if k == ref:
            continue
        for kn, q in kinds.items():
            for pn, p in PERIODS:
                d, lo, hi, v = m36.boot_diff(in_period(al[k][q], p), in_period(al[ref][q], p), in_period(yy[q], p), rng)
                rows.append({"variant": k, "hours": kn, "period": pn, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "110_compare.csv", index=False)
    print("\n3. Minus the same model without the change, 95% day-block bootstrap (negative = the change helps):")
    print(C.round(1).to_string(index=False))
    al.assign(actual=yy).to_csv(RESULTS / "110_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\110_*")


if __name__ == "__main__":
    main()
