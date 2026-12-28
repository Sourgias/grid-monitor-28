r"""
109_where_models_differ.py  -  Model 1 against Model 2 by kind of hour and period: which one is for whom?
-----------------------------------------------------------------------------------------------------------
Needs   : results\108_predictions.csv.gz (108), results\71_predictions.csv.gz (ADMIE),
          prepared hourly table (31) for the surplus
Writes  : results\109_where_models_differ.csv

WHY
  75 split surplus and other hours for the blend of 74 (LSTM S18). Model 2 is the blend of 71 (L5), so the
  same split is needed for it, to say when each of our two models is the right one to use.

WHAT IT DOES (description only: no model is trained, nothing is chosen)
  Surplus hour = ADMIE's renewables forecast above its demand forecast (known at 12:00 on D-1).
  For validation, 2025 alone, test and fresh, and for no-surplus, surplus and deep surplus (> 1,500 MW)
  hours: MAE of ADMIE, Model 1 (tuned C2) and Model 2 (L5 + C2), and Model 2 minus Model 1 with the 95%
  day-block bootstrap of 36.

Run:  python 109_where_models_differ.py            (a few seconds)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
PERIODS = [("validation", "2024-04-01", "2026-01-01"), ("of which 2025", "2025-01-01", "2026-01-01"),
           ("test 2026", "2026-01-01", "2026-11-01"), ("fresh", "2026-11-01", "2026-12-09")]


def main():
    pd.set_option("display.width", 200)
    P = m36.read(RESULTS / "108_predictions.csv.gz")
    y, m1, m2 = P["actual"], P["tuned C2 [Model 1]"], P["L5 + C2 [Model 2]"]
    adm = m36.read(RESULTS / "71_predictions.csv.gz")["ADMIE published"].reindex(P.index)
    h = m36.read(m36.HOURLY_FILE)
    s = (h["res_fc"] - h["load_fc"]).reindex(P.index)
    kinds = {"no surplus": s <= 0, "surplus": s > 0, "surplus > 1,500 MW": s > 1500}
    rng = np.random.default_rng(109)
    rows = []
    for pn, a, b in PERIODS:
        for kn, k in kinds.items():
            t = k & (P.index >= a) & (P.index < b)
            d, lo, hi, v = m36.boot_diff(m2[t], m1[t], y[t], rng)
            rows.append({"period": pn, "hours": kn, "n": int(t.sum()), "ADMIE": (adm - y)[t].abs().mean(),
                         "Model 1": (m1 - y)[t].abs().mean(), "Model 2": (m2 - y)[t].abs().mean(),
                         "M2 - M1": d, "ci_lo": lo, "ci_hi": hi, "Model 2 is": v})
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "109_where_models_differ.csv", index=False)
    print("MAE (MW) and Model 2 minus Model 1, 95% day-block bootstrap (negative = Model 2 better):")
    print(T.round(1).to_string(index=False))
    print("\nSaved results\\109_where_models_differ.csv")


if __name__ == "__main__":
    main()
