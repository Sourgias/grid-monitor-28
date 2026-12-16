r"""
75_blend_by_surplus.py  -  where does the LSTM blend of 74 help? Surplus hours vs the other hours
------------------------------------------------------------------------------------------------------
Needs   : results\74_predictions.csv.gz (74), what 36 needs (ADMIE's forecasts)
Writes  : results\75_by_surplus.csv, results\75_by_size.csv

WHY
  In 74 the 50/50 blend (tuned LSTM + tuned C2) was no better than the tuned C2 on VALIDATION but clearly
  better on TEST 2026 (-9.5 MW). The same pattern appeared in 59 (L2), in the teammate's L4 and in his 71 (L5).
  One explanation: the LSTM reads a day as a 24-hour sequence and may follow the gradual midday drop of
  a curtailment day better than trees, which judge each hour on its own.
  If so, the blend should help on likely-curtailment hours in BOTH periods.

WHAT IT DOES (describes only: no model and no weight is chosen here, so looking at TEST is allowed)
  Likely-curtailment ("surplus") hours = ADMIE's forecast renewables > ADMIE's forecast demand, an input
  published by 09:20 on the day before, so known at the 12:00 deadline (the market price is not: ~13:00).
  For each period and group: hours, MAE of the tuned C2, MAE of the blend, the difference and the
  day-block bootstrap of 36.

HOW TO READ IT (written before running)
  - Blend better on surplus hours in VALIDATION too  -> a blend with 2 weights (surplus / other hours)
    is worth a proper test under the rules of 70/71.
  - Blend better on surplus hours only in TEST       -> the idea cannot be trained honestly on VALIDATION
    yet: it is reported as a finding, not used.

PART 2, SURPLUS SIZE (added after part 1, still description only)
  Surplus hours split by the size of ADMIE's forecast surplus (0-500, 500-1500, 1500-3000, > 3000 MW), for
  2024 (Apr-Dec), 2025 and 2026 (Jan-Oct). Above 3000 MW there are almost no hours before 2026, so only
  the 1500-3000 band can be compared across periods. Two explanations, two predictions:
    - ADMIE changed something in 2026: at the SAME size the blend is worse in 2024-25 and better in 2026.
    - It is only about depth: at the same size the blend behaves the same in all periods.

Run:  python 75_blend_by_surplus.py --fresh-end 2026-12-08
"""
import argparse

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

RESULTS = PROJECT_DIR / "results"
VALIDATION = ("2024-04-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
C2 = "C2 tuned (70)"
BLEND = "Blend 50/50: LSTM + tuned C2"

m36 = load_script("36_admie_error_model.py")


def main():
    ap = argparse.ArgumentParser(description="Blend of 74 vs tuned C2, on surplus hours and other hours.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    args = ap.parse_args()
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", ("2026-11-01", args.fresh_end))]
                                                              if args.fresh_end else [])
    rng = np.random.default_rng(42)

    P = m36.read(RESULTS / "74_predictions.csv.gz")
    y, adm, F, A, W, _ = m36.build_features()
    surplus = (A["admie_res"] - A["admie_load"]).reindex(P.index) > 0
    y = P["actual"]

    rows = []
    for name, p in periods:
        for group, mask in [("surplus hours", surplus), ("other hours", ~surplus), ("all hours", surplus | ~surplus)]:
            k = in_period(mask, p)
            idx = k.index[k.to_numpy()]
            a, b, yy = P[BLEND].reindex(idx), P[C2].reindex(idx), y.reindex(idx)
            d, lo, hi, v = m36.boot_diff(a, b, yy, rng)
            rows.append({"period": name, "group": group, "hours": len(idx),
                         "share of hours": len(idx) / len(in_period(mask, p)),
                         "MAE tuned C2": (b - yy).abs().mean(), "MAE blend": (a - yy).abs().mean(),
                         "diff (blend - C2)": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "75_by_surplus.csv", index=False)
    pd.set_option("display.width", 220)
    print("Blend of 74 vs tuned C2 (negative = blend better), 95% day-block bootstrap:")
    print(T.round(2).to_string(index=False))

    # ---------------- part 2: by size of the forecast surplus
    size = (A["admie_res"] - A["admie_load"]).reindex(P.index)
    bands = [("0-500", 0, 500), ("500-1500", 500, 1500), ("1500-3000", 1500, 3000), ("> 3000", 3000, 1e9)]
    years = [("2024 Apr-Dec", ("2024-04-01", "2024-12-31")), ("2025", ("2025-01-01", "2025-12-31")), ("2026 Jan-Oct", TEST)]
    rows = []
    for yname, p in years:
        for bname, lo_, hi_ in bands:
            k = in_period((size > lo_) & (size <= hi_), p)
            idx = k.index[k.to_numpy()]
            if len(idx) == 0:
                rows.append({"period": yname, "surplus size (MW)": bname, "hours": 0})
                continue
            a, b, yy = P[BLEND].reindex(idx), P[C2].reindex(idx), y.reindex(idx)
            d, lo, hi, v = m36.boot_diff(a, b, yy, rng)
            rows.append({"period": yname, "surplus size (MW)": bname, "hours": len(idx),
                         "MAE tuned C2": (b - yy).abs().mean(), "MAE blend": (a - yy).abs().mean(),
                         "diff (blend - C2)": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    Z = pd.DataFrame(rows)
    Z.to_csv(RESULTS / "75_by_size.csv", index=False)
    print("\n2. Surplus hours by size of ADMIE's forecast surplus (negative = blend better):")
    print(Z.round(1).to_string(index=False))
    print("\nSaved results\\75_by_surplus.csv and results\\75_by_size.csv")


if __name__ == "__main__":
    main()
