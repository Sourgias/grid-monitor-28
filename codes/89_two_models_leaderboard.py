r"""
89_two_models_leaderboard.py  -  one leaderboard on the SAME hours; the scientific model and the operational model
------------------------------------------------------------------------------------------------------------------
Needs   : results\88_predictions.csv.gz (tuned C2 and C2 + surplus miss), results\74_predictions.csv.gz (our blend),
          results\71_predictions.csv.gz (Giorgos: L4 / L5 blends)
Writes  : results\89_leaderboard.csv, results\89_by_hours.csv, results\89_vs_c2.csv

TWO MODELS, TWO QUESTIONS (decided 17 Dec 2026, before this script was run)
  Model 1, scientific: tuned C2 (70). Chosen on validation only, with the 2 MW + bootstrap rule. Its 2026
           numbers are honest because nobody used them to choose it.
  Model 2, operational: what someone would use to buy electricity tomorrow, accepting that 2026 looks different.
           RULE, fixed now: the candidate with the LOWEST MAE on 2026 (1 Jan - 8 Dec, test + fresh together),
           on the hours that all candidates have. Risk, said openly: it is chosen on data already seen; if the
           2026 change at ADMIE reverses, it may miss by more than C2.

WHAT IT DOES (description; no model is trained here)
  Reads the predictions, keeps only hours where every candidate and the actual value exist, and gives:
  1. MAE on validation (Apr 2024 - Dec 2025), test (Jan - Oct 2026), fresh (1 Nov - 8 Dec 2026), 2026 all,
     and the last 3 months (Sep - 8 Dec 2026).
  2. 2026, split into surplus hours (ADMIE res forecast > load forecast) and no-surplus hours.
  3. Each candidate minus tuned C2 on 2026, 95% day-block bootstrap of 36.
  Then applies the operational rule and prints Model 1 and Model 2.

Run:  python 89_two_models_leaderboard.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")

PERIODS = [("validation", ("2024-04-01", "2025-12-31")), ("test 2026", ("2026-01-01", "2026-10-31")),
           ("fresh", ("2026-11-01", "2026-12-08")), ("2026 all", ("2026-01-01", "2026-12-08")),
           ("last 3 months", ("2026-09-01", "2026-12-08"))]
RULE_PERIOD = ("2026-01-01", "2026-12-08")
BASE = "tuned C2 (70) [Model 1]"

SOURCES = [  # (file, column in file, name here)
    ("88_predictions.csv.gz", "none (tuned C2)", BASE),
    ("88_predictions.csv.gz", "+ surplus miss, 14 days", "C2 + surplus miss 14 d (88)"),
    ("74_predictions.csv.gz", "Blend 50/50: LSTM + tuned C2", "blend LSTM S18 + C2 (74)"),
    ("71_predictions.csv.gz", "Blend 50/50: L4 + C2 tuned", "blend L4 + C2 (71, Giorgos)"),
    ("71_predictions.csv.gz", "Blend 50/50: L5 + C2 tuned", "blend L5 + C2 (71, Giorgos)"),
    ("71_predictions.csv.gz", "Blend, monthly weight: L5 + C2 tuned", "blend L5 + C2, monthly weight (71, Giorgos)"),
    ("71_predictions.csv.gz", "ADMIE published", "ADMIE published (reference)"),
]


def main():
    pd.set_option("display.width", 230)
    cols, actual = {}, None
    for f, c, name in SOURCES:
        p = m36.read(RESULTS / f)
        cols[name] = p[c]
        if actual is None:
            actual = p["actual"]
    P = pd.DataFrame(cols)
    P["actual"] = actual.reindex(P.index)
    n_all = len(P)
    P = P.dropna()
    print(f"Hours kept (every candidate and the actual exist): {len(P)} of {n_all}")
    y = P.pop("actual")

    # ---------------- 1. leaderboard
    L = pd.DataFrame({pn: {k: (in_period(P[k], p) - in_period(y, p)).abs().mean() for k in P} for pn, p in PERIODS})
    L = L.sort_values("2026 all")
    L.to_csv(RESULTS / "89_leaderboard.csv")
    print("\n1. MAE (MW) on the same hours, sorted by 2026 all:")
    print(L.round(1).to_string())

    # ---------------- 2. surplus / no-surplus, 2026
    h = m36.read(m36.HOURLY_FILE)
    sur = (h["res_fc"] - h["load_fc"]).reindex(P.index)
    k26 = (P.index >= pd.Timestamp(RULE_PERIOD[0])) & (P.index < pd.Timestamp(RULE_PERIOD[1]) + pd.Timedelta(days=1))
    rows = {}
    for lab, msk in [("surplus hours", (sur > 0).to_numpy()), ("no-surplus hours", (sur <= 0).to_numpy())]:
        sel = k26 & msk
        rows[f"{lab} 2026 (n={int(sel.sum())})"] = {k: (P[k][sel] - y[sel]).abs().mean() for k in P}
    H = pd.DataFrame(rows).loc[L.index]
    H.to_csv(RESULTS / "89_by_hours.csv")
    print("\n2. 2026 (1 Jan - 8 Dec), MAE by kind of hour (MW):")
    print(H.round(1).to_string())

    # ---------------- 3. vs tuned C2, 2026
    rng = np.random.default_rng(89)
    rows = []
    for k in P:
        if k == BASE or k.startswith("ADMIE"):
            continue
        for pn, p in [("validation", PERIODS[0][1]), ("2026 all", RULE_PERIOD), ("fresh", PERIODS[2][1])]:
            d, lo, hi, v = m36.boot_diff(in_period(P[k], p), in_period(P[BASE], p), in_period(y, p), rng)
            rows.append({"candidate": k, "period": pn, "diff vs tuned C2": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "89_vs_c2.csv", index=False)
    print("\n3. Minus tuned C2, 95% day-block bootstrap (negative = better than tuned C2):")
    print(C.round(1).to_string(index=False))

    # ---------------- the two models
    cand = [k for k in L.index if not k.startswith("ADMIE")]
    op = min(cand, key=lambda k: L.loc[k, "2026 all"])
    second = sorted(cand, key=lambda k: L.loc[k, "2026 all"])[1]
    d, lo, hi, v = m36.boot_diff(in_period(P[op], RULE_PERIOD), in_period(P[second], RULE_PERIOD),
                                 in_period(y, RULE_PERIOD), rng)
    print("\nTHE TWO MODELS")
    print(f"  Model 1, scientific : {BASE}  (validation {L.loc[BASE, 'validation']:.1f}, 2026 {L.loc[BASE, '2026 all']:.1f} MW)")
    print(f"  Model 2, operational: {op}  (2026 {L.loc[op, '2026 all']:.1f} MW, validation {L.loc[op, 'validation']:.1f} MW)")
    print(f"    vs runner-up {second}: {d:+.1f} MW on 2026, 95% [{lo:.1f}, {hi:.1f}], {v}")
    print("    Risk: chosen on 2026, which we have already seen. If ADMIE's 2026 change reverses, it may miss by more than Model 1.")
    print("\nSaved results\\89_*.csv")


if __name__ == "__main__":
    main()
