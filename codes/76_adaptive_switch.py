r"""
76_adaptive_switch.py  -  would adapting to ADMIE's 2026 change have paid off? A rule that uses the past only
------------------------------------------------------------------------------------------------------
Needs   : results\74_predictions.csv.gz (74), what 36 needs (ADMIE's forecasts)
Writes  : results\76_choices.csv, results\76_scores.csv, results\76_compare.csv, results\76_predictions.csv.gz

WHY
  In 74/75 the 50/50 blend (tuned LSTM + tuned C2) was clearly better than the tuned C2 on surplus hours
  (ADMIE forecast renewables > forecast demand) from January 2026 on (-30 to -40 MW), and somewhat worse
  on those hours in 2024-25. The switch is sudden, as if something changed in 2026 (ADMIE's forecast or
  how curtailment is run). Choosing on 2024-25 alone picks the best model for a world that may be gone.
  The question here: would a forecaster who ADAPTS, using only the past, have gained?

THE RULE (fixed on 16 December 2026, before any month after 8 December 2026 is known)
  At the start of every month, separately for surplus hours and for the other hours:
    look at the last WINDOW = 3 finished months, those hours only;
    use for the whole coming month whichever of {tuned C2, blend} had the lower MAE there
    (a tie, or no such hours in the window, -> tuned C2).
  The first decision is for July 2024 (April-June 2024 are its window). The month being forecast is never
  seen when its choice is made.

HOW TO READ IT (written before running)
  - "Adapting works" if the rule beats the tuned C2 clearly (day-block bootstrap of 36) over TEST and
    FRESH together, AND is not clearly worse than the tuned C2 on VALIDATION (Jul 2024 - Dec 2025).
  - Caveat: the idea came from looking at 2026, so its 2026 score is optimistic. The clean test is every
    month after 8 December 2026, scored with this rule unchanged (re-run 70, 74 and this script with a
    later --fresh-end as months come in).

Run:  python 76_adaptive_switch.py --fresh-end 2026-12-08
"""
import argparse

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

RESULTS = PROJECT_DIR / "results"
VALIDATION = ("2024-07-01", "2025-12-31")      # the first decided month is July 2024
TEST = ("2026-01-01", "2026-10-31")
WINDOW = 3
C2 = "C2 tuned (70)"
BLEND = "Blend 50/50: LSTM + tuned C2"

m36 = load_script("36_admie_error_model.py")


def main():
    ap = argparse.ArgumentParser(description="Adaptive switch C2 / blend, per surplus and other hours, past 3 months only.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    rng = np.random.default_rng(42)
    pd.set_option("display.width", 220)

    P = m36.read(RESULTS / "74_predictions.csv.gz")
    if fresh:
        P = P[P.index <= pd.Timestamp(fresh[1]) + pd.Timedelta(hours=23)]
    y = P["actual"]
    _, _, _, A, _, _ = m36.build_features()
    surplus = ((A["admie_res"] - A["admie_load"]).reindex(P.index) > 0).rename("surplus")
    err_c2, err_bl = (P[C2] - y).abs(), (P[BLEND] - y).abs()
    month = P.index.to_period("M")

    # ---------------- the rule, month by month
    rows, rule = [], pd.Series(index=P.index, dtype=float)
    for m in pd.period_range(VALIDATION[0], month.max(), freq="M"):
        past = (month >= m - WINDOW) & (month < m)
        now = month == m
        for group, g in [("surplus", surplus), ("other", ~surplus)]:
            k = past & g.to_numpy()
            if k.sum() == 0:
                pick, d = "C2", np.nan
            else:
                d = err_bl[k].mean() - err_c2[k].mean()
                pick = "blend" if d < 0 else "C2"
            cur = now & g.to_numpy()
            rule[cur] = (P[BLEND] if pick == "blend" else P[C2])[cur]
            rows.append({"month": str(m), "group": group, "window hours": int(k.sum()),
                         "window diff (blend - C2)": d, "choice": pick, "hours this month": int(cur.sum())})
    CH = pd.DataFrame(rows)
    CH.to_csv(RESULTS / "76_choices.csv", index=False)
    piv = CH.pivot(index="month", columns="group", values="choice")
    print("1. Choices of the rule (decided from the 3 months before each month):")
    print(piv.to_string())

    # ---------------- scores
    Q = pd.DataFrame({"tuned C2": P[C2], "always blend": P[BLEND], "adaptive rule": rule}).dropna()
    Q.assign(actual=y.reindex(Q.index)).to_csv(RESULTS / "76_predictions.csv.gz", compression="gzip")
    yy = y.reindex(Q.index)
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh), ("TEST + FRESH", (TEST[0], fresh[1]))]
                                                              if fresh else [])
    S = pd.DataFrame({n: {k: (in_period(Q[k], p) - in_period(yy, p)).abs().mean() for k in Q} for n, p in periods})
    S.to_csv(RESULTS / "76_scores.csv")
    print("\n2. MAE (MW):")
    print(S.round(1).to_string())
    rows = []
    for k in ["adaptive rule", "always blend"]:
        for n, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(Q[k], p), in_period(Q["tuned C2"], p), in_period(yy, p), rng)
            rows.append({"forecast": k, "period": n, "diff vs tuned C2": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "76_compare.csv", index=False)
    print("\n3. Differences, 95% day-block bootstrap (negative = better than the tuned C2):")
    print(C.round(1).to_string(index=False))

    r = C[C.forecast == "adaptive rule"].set_index("period")
    if fresh:
        ok = r.loc["TEST + FRESH", "verdict"] == "clearly BETTER" and r.loc["VALIDATION", "verdict"] != "clearly WORSE"
        print("\n4. " + ("Adapting WORKS on the data so far (2026 is optimistic: the clean test is the months after "
                         "8 Dec 2026)." if ok else "Adapting does NOT pay off on the data so far."))
    print("\nSaved results\\76_*.csv and results\\76_predictions.csv.gz")


if __name__ == "__main__":
    main()
