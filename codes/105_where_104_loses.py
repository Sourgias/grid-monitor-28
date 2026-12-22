r"""
105_where_104_loses.py  -  where in 2026 is the similarity-weighted C2 (104) worse than tuned C2? No training.
--------------------------------------------------------------------------------------------------------------
Needs   : results\104_predictions.csv.gz (from 104); prepared hourly table (31) for the surplus
Writes  : results\105_by_month.csv, results\105_by_quarter.csv, results\105_by_part_of_day.csv

WHY
  104's setting chosen on validation (L 30 days, tau 0.15) beat tuned C2 on validation by 3.0 MW (clearly),
  but on test (Jan-Oct 2026) it was 5.0 MW worse (not clear). An average can hide a few bad months.
  Its weights show that it gave 2025 only 0.15-0.25 from Dec 2025 - Jan 2026, while ADMIE's deep-surplus
  miss in Q1 2026 was large again (102: 1,829 MW, worse than Q1 2025).

WHAT IT DOES (description only; reads saved predictions)
  For 1 Jan - 8 Dec 2026, candidate = "L 30 d, tau 0.15", base = "none (tuned C2)".
  1. By month: hours, MAE of both, difference (candidate - base), and each month's share of the total
     difference (difference x hours / all hours), split into surplus and no-surplus hours. Bias of both on
     surplus hours.
  2. By quarter: the same differences with the day-block bootstrap of 36 (95%), surplus and no-surplus.
  3. Test (Jan-Oct) by part of day: night 0-5, morning 6-10, midday 11-16, evening 17-23.

HOW TO READ IT (written before running)
  Forgot 2025 too early : the loss sits on surplus hours of Q1 (maybe Q2) 2026, and the candidate's bias
                          there is more negative (it under-corrects ADMIE's large miss).
  Forgot too late       : the loss sits on surplus hours of Q3 2026, with a more positive bias.
  Just noise            : small differences spread over all months, none clear.

Run:  python 105_where_104_loses.py            (a few seconds)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
CAND, BASE = "L 30 d, tau 0.15", "none (tuned C2)"
START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-09")
TEST_END = pd.Timestamp("2026-11-01")
PARTS = [("night 0-5", 0, 5), ("morning 6-10", 6, 10), ("midday 11-16", 11, 16), ("evening 17-23", 17, 23)]

m36 = load_script("36_admie_error_model.py")


def main():
    pd.set_option("display.width", 220)
    P = m36.read(RESULTS / "104_predictions.csv.gz")
    h = m36.read(m36.HOURLY_FILE)
    d = pd.DataFrame({"cand": P[CAND], "base": P[BASE], "y": P["actual"],
                      "surplus": (h["res_fc"] - h["load_fc"]).reindex(P.index)})
    d = d[(d.index >= START) & (d.index < END)].dropna(subset=["cand", "base", "y"])
    d["kind"] = np.where(d["surplus"] > 0, "surplus", "no surplus")
    d["e_c"], d["e_b"] = d["cand"] - d["y"], d["base"] - d["y"]
    d["diff"] = d["e_c"].abs() - d["e_b"].abs()
    n_all = len(d[d.index < TEST_END])
    print(f"Test hours (Jan-Oct 2026): {n_all}. Overall difference (candidate - tuned C2) on test: "
          f"{d.loc[d.index < TEST_END, 'diff'].mean():+.1f} MW")

    # ---------------- 1. by month
    rows = []
    for (m, k), g in d.groupby([d.index.to_period("M"), "kind"]):
        rows.append({"month": str(m), "hours": k, "n": len(g), "MAE tuned C2": g["e_b"].abs().mean(),
                     "MAE 104": g["e_c"].abs().mean(), "diff": g["diff"].mean(),
                     "share of test diff": g["diff"].sum() / n_all if m.to_timestamp() < TEST_END else np.nan,
                     "bias tuned C2": g["e_b"].mean(), "bias 104": g["e_c"].mean()})
    M = pd.DataFrame(rows)
    M.to_csv(RESULTS / "105_by_month.csv", index=False)
    print("\n1. By month (MW; diff = MAE 104 - MAE tuned C2, negative = 104 better;")
    print("   'share' = how many MW of the overall test difference this month and kind of hour carry):")
    for k in ["surplus", "no surplus"]:
        print(f"\n   {k} hours:")
        print(M[M.hours == k].drop(columns="hours").round(1).to_string(index=False))

    # ---------------- 2. by quarter, with bootstrap
    rng = np.random.default_rng(105)
    rows = []
    for (q, k), g in d.groupby([d.index.to_period("Q"), "kind"]):
        if g.index.normalize().nunique() < 5:
            continue
        diff, lo, hi, v = m36.boot_diff(g["cand"], g["base"], g["y"], rng)
        rows.append({"quarter": str(q), "hours": k, "n": len(g), "diff": diff, "ci_lo": lo, "ci_hi": hi, "verdict": v,
                     "bias tuned C2": g["e_b"].mean(), "bias 104": g["e_c"].mean()})
    Q = pd.DataFrame(rows)
    Q.to_csv(RESULTS / "105_by_quarter.csv", index=False)
    print("\n2. By quarter, 95% day-block bootstrap (Q4 = 1 Oct - 8 Dec):")
    print(Q.round(1).to_string(index=False))

    # ---------------- 3. test, by part of day
    t = d[d.index < TEST_END]
    rows = []
    for name, a, b in PARTS:
        for k in ["surplus", "no surplus"]:
            g = t[(t.index.hour >= a) & (t.index.hour <= b) & (t.kind == k)]
            if len(g) == 0:
                continue
            rows.append({"part of day": name, "hours": k, "n": len(g), "diff": g["diff"].mean(),
                         "share of test diff": g["diff"].sum() / n_all})
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "105_by_part_of_day.csv", index=False)
    print("\n3. Test (Jan-Oct 2026) by part of day:")
    print(T.round(1).to_string(index=False))
    print("\nSaved results\\105_*.csv")


if __name__ == "__main__":
    main()
