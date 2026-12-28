r"""
108_frozen_candidates.py  -  the three frozen candidates on the SAME hours as the leaderboard of 89
---------------------------------------------------------------------------------------------------
Needs   : results\88_predictions.csv.gz, 74_predictions.csv.gz, 71_predictions.csv.gz (as 89),
          results\104_predictions.csv.gz (104)
Writes  : results\108_leaderboard.csv, results\108_compare.csv, results\108_predictions.csv.gz

WHY
  88, L5 + 88 and 104 are frozen for new months. 72 (Giorgos) already scores 88 and L5 + 88 on the 22,080
  hours of 89, against tuned C2. 104 was scored only on its own (larger) set of hours. This script adds 104
  on the same hours, and compares all three with Model 2 (L5 + C2) as well. Its numbers for 88 and L5 + 88
  must match results\72_same_hours_mae.csv.

WHAT IT DOES (no model is trained)
  L5 is read from 71's predictions; a check rebuilds the saved L5 + C2 blend from it.
  L5 + 88 = (L5 + C2 with ADMIE's surplus miss, 14 days) / 2.
  MAE on validation, test and fresh; differences from tuned C2 and from Model 2 (L5 + C2) with the 95%
  day-block bootstrap of 36.

HOW TO READ IT
  2026 has been seen. Nothing is chosen here; the judge is the months after 8 Dec 2026.
  From now on L5 + 88 and the other two must not change.

Run:  python 108_frozen_candidates.py            (a few seconds)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
m89 = load_script("89_two_models_leaderboard.py")
PERIODS = m89.PERIODS[:3]
C2, M2 = "tuned C2 [Model 1]", "L5 + C2 [Model 2]"


def main():
    pd.set_option("display.width", 200)
    cols, actual = {}, None
    for f, c, name in m89.SOURCES:
        p = m36.read(RESULTS / f)
        cols[name] = p[c]
        if actual is None:
            actual = p["actual"]
    A = pd.DataFrame(cols)
    A["actual"] = actual.reindex(A.index)
    A = A.dropna()                                   # exactly the hours of 89
    y = A.pop("actual")
    c2, m2 = A[m89.BASE], A["blend L5 + C2 (71, Giorgos)"]
    l5 = m36.read(RESULTS / "71_predictions.csv.gz")["L5 average of the top settings"].reindex(A.index)
    print(f"Check: (L5 + C2) / 2 vs the saved blend, max |difference| = {((l5 + c2) / 2 - m2).abs().max():.3f} MW")
    s88 = A["C2 + surplus miss 14 d (88)"]
    p104 = m36.read(RESULTS / "104_predictions.csv.gz")["L 30 d, tau 0.15"].reindex(A.index)
    P = pd.DataFrame({C2: c2, M2: m2, "88": s88, "L5 + 88": (l5 + s88) / 2, "104": p104})
    print(f"Hours: {len(P)}; missing: {int(P.isna().sum().sum())}")

    T = pd.DataFrame({pn: {k: (in_period(P[k], p) - in_period(y, p)).abs().mean() for k in P} for pn, p in PERIODS})
    T.to_csv(RESULTS / "108_leaderboard.csv")
    print("\nMAE (MW):")
    print(T.round(1).to_string())

    rng = np.random.default_rng(108)
    rows = []
    for ref in [C2, M2]:
        for k in ["88", "L5 + 88", "104"]:
            for pn, p in PERIODS:
                d, lo, hi, v = m36.boot_diff(in_period(P[k], p), in_period(P[ref], p), in_period(y, p), rng)
                rows.append({"candidate": k, "vs": ref, "period": pn, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "108_compare.csv", index=False)
    print("\nDifferences, 95% day-block bootstrap (negative = candidate better):")
    print(C.round(1).to_string(index=False))
    P.assign(actual=y).to_csv(RESULTS / "108_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\108_*")


if __name__ == "__main__":
    main()
