r"""
70_tune_c2.py  -  tune the settings of C2's two models, and check that the tuning generalises
------------------------------------------------------------------------------------------------------
Needs   : what 53 needs; results\53_predictions.csv.gz (only to check that the baseline reproduces 53)
Writes  : results\70_configs.csv, results\70_search.csv, results\70_split.csv, results\70_stability.csv,
          results\70_final.csv, results\70_compare.csv, results\70_predictions.csv.gz

WHY
  53 chose C2's INPUTS, but the settings of its two models were never searched: the trees and the
  Ridge still use the hand-set values of 36 (trees: 400 iterations, learning rate 0.03, 15 leaves,
  100 samples per leaf, L2 1.0; Ridge: alpha 10). The LSTM of 59 only became competitive once it was
  tuned, so C2 deserves the same chance. Tuning many settings on one period is also how the committee
  of 61 looked good and then failed, so the search is checked on months it did not see before anything
  is picked (same idea as 65).

WHAT IS SEARCHED (C2 = average of Ridge and trees, as in 53; inputs exactly as C2)
  trees : N_CONFIGS random settings (seed 68, kept from the first run as 68_tune_c2.py) of learning rate, iterations, leaves, samples per leaf
          and L2, plus the current setting ("as 36")
  Ridge : alpha in 1, 3, 10, 30, 100
  Every (trees, alpha) pair is scored as the average of the two forecasts, walk-forward by month.

PARTS (parts 1-3 use VALIDATION only; TEST and FRESH are only scored in part 4)
  1 search     walk-forward forecasts for every setting over VALIDATION (Apr 2024 - Dec 2025)
  2 split      pick the best pair on Apr-Dec 2024 and score it on 2025 against the current C2,
               and the reverse (pick on 2025, score on Apr-Dec 2024)
  3 stability  12 random halves of the 21 VALIDATION months: pick on one half, score on the other
  4 final      the best pair on all of VALIDATION, refit for TEST (and FRESH), next to the current C2

RULES, SET BEFORE RUNNING (not changed after seeing results)
  - The tuning "generalises" only if the picked pair beats the current C2 on BOTH held-out halves of
    part 2 AND in at least 9 of 12 repeats of part 3.
  - The best pair replaces C2 only if the tuning generalises AND it beats C2 on all of VALIDATION by
    more than 2 MW AND the day-block bootstrap of 36 says "clearly BETTER".
  - TEST (already seen) and FRESH are reported for the record; nothing is chosen on them.

Run:  python 70_tune_c2.py --fresh-end 2026-12-08        (about 30-60 minutes on a desktop CPU)
      python 70_tune_c2.py --configs 4                   (quick check that everything runs)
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
HALF_A = ("2024-04-01", "2024-12-31")
HALF_B = ("2025-01-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
TOL_MW = 2.0
N_CONFIGS = 30
REPEATS = 12
ALPHAS = [1, 3, 10, 30, 100]
BASE_TREES = dict(learning_rate=0.03, max_iter=400, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0)
BASE_ALPHA = 10
SPACE = dict(learning_rate=[0.02, 0.03, 0.05, 0.08, 0.1], max_iter=[200, 400, 700, 1000],
             max_leaf_nodes=[7, 15, 31, 63], min_samples_leaf=[20, 50, 100, 200, 400],
             l2_regularization=[0.0, 0.5, 1.0, 3.0, 10.0])
C2_COL = "C2 + curtailment + weather"

m53 = load_script("53_tune_2024_26.py")
m36, m50 = m53.m36, m53.m50


# ------------------------------------------------------------------ inputs of C2, exactly as 53
def c2_inputs():
    y, adm, F, A, W, P = m36.build_features()
    h = m36.read(m36.HOURLY_FILE)
    K = m53.curtailment_features(y.index, F, A, h)
    V1, V2 = m50.build(y, F, P)
    WX = V2[[c for c in V2 if c not in V1 and c not in K and c not in F and c not in A]]
    X = pd.concat([F, A, K, WX], axis=1)
    return X.loc[:, ~X.columns.duplicated()], y, adm


def trees(cfg):
    return lambda: HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **cfg)


def ridge(alpha):
    return lambda: make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def wf(X, y, adm, make, fill_median, first, last):
    """53's walk-forward (gap y - adm, forecast = ADMIE + gap), for the months first..last only."""
    m53.WF_START, m53.WF_END = first, last
    return m53.wf(X, y, adm, make, fill_median)


def configs(n):
    rng = np.random.default_rng(68)
    out, seen = [("as 36", BASE_TREES)], {tuple(BASE_TREES.values())}
    while len(out) < n + 1:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        if tuple(c.values()) in seen:
            continue
        seen.add(tuple(c.values()))
        out.append((f"T{len(out):02d}", c))
    return out


def mae(f, y, period):
    e = (in_period(f, period) - in_period(y, period)).dropna()
    return e.abs().mean()


def mae_months(f, y, months):
    k = f.index.to_period("M").isin(months)
    return (f[k] - y.reindex(f.index)[k]).abs().mean()


def main():
    ap = argparse.ArgumentParser(description="Tune C2's settings; check the tuning on unseen months first.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    ap.add_argument("--configs", type=int, default=N_CONFIGS, help="number of random tree settings")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    rng = np.random.default_rng(42)
    pd.set_option("display.width", 220)

    X, y, adm = c2_inputs()
    print(f"C2 inputs: {X.shape[1]} columns")
    CF = configs(args.configs)
    pd.DataFrame([{"name": n, **c} for n, c in CF]).to_csv(RESULTS / "70_configs.csv", index=False)

    # ---------------- 1. search over VALIDATION
    vfirst, vlast = VALIDATION[0], "2025-12-01"
    t0 = time.time()
    R = {a: wf(X, y, adm, ridge(a), True, vfirst, vlast) for a in ALPHAS}
    G = {}
    for i, (name, cfg) in enumerate(CF):
        t1 = time.time()
        G[name] = wf(X, y, adm, trees(cfg), False, vfirst, vlast)
        print(f"  {i + 1:>2}/{len(CF)} {name}: {mae(G[name], y, VALIDATION):6.1f} MW alone, {time.time() - t1:4.0f} s")
    print(f"1. search done in {(time.time() - t0) / 60:.0f} min")

    pairs = {(g, a): (G[g] + R[a]) / 2 for g in G for a in ALPHAS}
    base = ("as 36", BASE_ALPHA)
    ref = m36.read(RESULTS / "53_predictions.csv.gz")[C2_COL]
    chk = pd.concat({"ref": ref, "base": pairs[base]}, axis=1).dropna()
    print(f"   check: current C2 rebuilt here vs 53_predictions, mean |difference| = "
          f"{(chk.ref - chk.base).abs().mean():.2f} MW (should be about 0)")
    S = pd.DataFrame([{"trees": g, "alpha": a, "MAE_validation": mae(p, y, VALIDATION),
                       "MAE_2024": mae(p, y, HALF_A), "MAE_2025": mae(p, y, HALF_B)}
                      for (g, a), p in pairs.items()]).sort_values("MAE_validation")
    S.to_csv(RESULTS / "70_search.csv", index=False)
    print("\n   best 8 pairs on VALIDATION (current C2 = trees 'as 36', alpha 10):")
    print(S.head(8).round(1).to_string(index=False))
    print(S[(S.trees == base[0]) & (S.alpha == base[1])].round(1).to_string(index=False, header=False))

    # ---------------- 2. split
    rows = []
    for pick_on, score_on in [(HALF_A, HALF_B), (HALF_B, HALF_A)]:
        best = min(pairs, key=lambda k: mae(pairs[k], y, pick_on))
        d, lo, hi, v = m36.boot_diff(in_period(pairs[best], score_on), in_period(pairs[base], score_on),
                                     in_period(y, score_on), rng)
        rows.append({"picked on": f"{pick_on[0][:7]}..{pick_on[1][:7]}", "scored on": f"{score_on[0][:7]}..{score_on[1][:7]}",
                     "trees": best[0], "alpha": best[1], "diff vs C2": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    SP = pd.DataFrame(rows)
    SP.to_csv(RESULTS / "70_split.csv", index=False)
    print("\n2. Split (negative = the tuned pair is better than the current C2 on months it did not see):")
    print(SP.round(1).to_string(index=False))
    split_ok = bool((SP["diff vs C2"] < 0).all())

    # ---------------- 3. stability
    months = pd.period_range(VALIDATION[0], VALIDATION[1], freq="M")
    rows = []
    for r in range(REPEATS):
        pick = rng.choice(len(months), size=len(months) // 2, replace=False)
        mp, ms = months[np.sort(pick)], months.delete(np.sort(pick))
        best = min(pairs, key=lambda k: mae_months(pairs[k], y, mp))
        rows.append({"repeat": r + 1, "trees": best[0], "alpha": best[1],
                     "diff vs C2 on held-out half": mae_months(pairs[best], y, ms) - mae_months(pairs[base], y, ms)})
    ST = pd.DataFrame(rows)
    ST.to_csv(RESULTS / "70_stability.csv", index=False)
    wins = int((ST["diff vs C2 on held-out half"] < 0).sum())
    print(f"\n3. Stability: the tuned pair beats the current C2 on the held-out half in {wins} of {REPEATS} repeats")
    print(ST.round(1).to_string(index=False))
    stab_ok = wins >= 9
    generalises = split_ok and stab_ok
    print(f"   -> tuning generalises: {'YES' if generalises else 'NO'} (split {'ok' if split_ok else 'failed'}, "
          f"stability {'ok' if stab_ok else 'failed'})")

    # ---------------- 4. final
    best = min(pairs, key=lambda k: mae(pairs[k], y, VALIDATION))
    print(f"\n4. Best pair on all of VALIDATION: trees {best[0]} {dict(CF)[best[0]]}, Ridge alpha {best[1]}")
    last = fresh[1] if fresh else TEST[1]
    lm = pd.Timestamp(last).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    out = {}
    for label, (g, a) in [("C2 (current settings)", base), ("C2 tuned", best)]:
        later = (wf(X, y, adm, trees(dict(CF)[g]), False, TEST[0], lm) + wf(X, y, adm, ridge(a), True, TEST[0], lm)) / 2
        out[label] = pd.concat([pairs[(g, a)], later])
    P = pd.DataFrame(out)
    P.assign(actual=y.reindex(P.index)).to_csv(RESULTS / "70_predictions.csv.gz", compression="gzip")
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh)] if fresh else [])
    FT = pd.DataFrame({name: {k: mae(P[k], y, p) for k in P} for name, p in periods})
    FT.to_csv(RESULTS / "70_final.csv")
    print("   MAE (MW):")
    print(FT.round(1).to_string())
    rows = []
    for name, p in periods:
        d, lo, hi, v = m36.boot_diff(in_period(P["C2 tuned"], p), in_period(P["C2 (current settings)"], p),
                                     in_period(y, p), rng)
        rows.append({"period": name, "diff (tuned - current)": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "70_compare.csv", index=False)
    print("\n   Differences, 95% day-block bootstrap (negative = tuned is better):")
    print(C.round(1).to_string(index=False))

    v = C.set_index("period").loc["VALIDATION"]
    ok = generalises and v["diff (tuned - current)"] < -TOL_MW and v["verdict"] == "clearly BETTER"
    print("\n5. " + ("The tuned settings REPLACE C2's." if ok else
                     "C2 KEEPS its settings (needs: tuning generalises, > 2 MW and clearly better on VALIDATION)."))
    print("\nSaved results\\70_*.csv and results\\70_predictions.csv.gz")


if __name__ == "__main__":
    main()
