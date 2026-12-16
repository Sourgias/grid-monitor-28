r"""
80_admie_change.py  -  did something change on ADMIE's side in 2026? ADMIE's own errors only, no models
------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31), as 36; results\74_predictions.csv.gz for part 3
Writes  : results\80_by_size_year.csv, results\80_monthly_surplus.csv, results\80_model_bias.csv

WHY
  75 showed that, at the SAME size of forecast surplus, the LSTM blend flips from clearly worse than the
  tuned C2 (2024-25) to clearly better (2026). That was seen through our models. If something changed on
  ADMIE's side, it should show in ADMIE's own published forecasts against what happened, with none of our
  models in between.

WHAT IT DOES (description only)
  Surplus hours = ADMIE's forecast renewables (res_fc) > ADMIE's forecast demand (load_fc).
  For every hour, errors as forecast minus actual (positive = ADMIE forecast too high):
    net error       = net-load forecast - measured net load   (= demand part - renewables part)
    demand part     = load_fc - load_scada   (includes the rooftop solar the meters do not see, which
                                              grows every year: look for steps, not slow drifts)
    renewables part = res_fc - res_scada     (positive = ADMIE expected more renewables than were
                                              measured, e.g. because some were curtailed)
  1. by year (2022-2026) and size band of the forecast surplus: hours, MAE and bias of the net error,
     bias of each part
  2. month by month on surplus hours (2024 on): the same biases, to see WHEN a change happens
  3 (added after 1-2): the BIAS of the tuned C2, the LSTM and the blend of 74 on surplus hours, by year
     and size band: does C2 keep correcting for a larger ADMIE miss than 2026 has?
  Note: rooftop solar (~3 GW at midday) sits in BOTH parts (demand and renewables) and cancels only in the
  net error, so only the net error can be compared directly.

HOW TO READ IT (written before running)
  - A sudden step in one month, in one part, at the same size band  -> ADMIE changed something, and we
    can say in which part (demand or renewables).
  - A slow drift, or nothing                                         -> the change is elsewhere (e.g. in
    how curtailment is run); we say we do not know.

Run:  python 80_admie_change.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
BANDS = [("0-500", 0, 500), ("500-1500", 500, 1500), ("1500-3000", 1500, 3000), ("> 3000", 3000, 1e9)]

m36 = load_script("36_admie_error_model.py")


def main():
    pd.set_option("display.width", 220)
    h = m36.read(m36.HOURLY_FILE)
    h = h[h.index < pd.Timestamp("2026-12-09")]
    d = pd.DataFrame({
        "surplus": h["res_fc"] - h["load_fc"],
        "net": h["residual_fc"] - h["residual_actual"],
        "demand": h["load_fc"] - h["load_scada"],
        "renewables": h["res_fc"] - h["res_scada"],
    }).dropna()
    d["year"] = d.index.year

    # ---------------- 1. by year and size band
    rows = []
    for yr in range(2022, 2027):
        for bname, lo, hi in BANDS:
            x = d[(d.year == yr) & (d.surplus > lo) & (d.surplus <= hi)]
            if len(x) == 0:
                rows.append({"year": yr, "surplus size (MW)": bname, "hours": 0})
                continue
            rows.append({"year": yr, "surplus size (MW)": bname, "hours": len(x),
                         "net MAE": x.net.abs().mean(), "net bias": x.net.mean(),
                         "demand-part bias": x.demand.mean(), "renewables-part bias": x.renewables.mean()})
    Y = pd.DataFrame(rows)
    Y.to_csv(RESULTS / "80_by_size_year.csv", index=False)
    print("1. ADMIE's errors on surplus hours, by year and size of the forecast surplus (MW; forecast - actual):")
    print(Y.round(0).to_string(index=False))

    # ---------------- 2. month by month, surplus hours
    s = d[(d.surplus > 0) & (d.index >= pd.Timestamp("2024-01-01"))]
    M = s.groupby(s.index.to_period("M")).agg(hours=("net", "size"), median_surplus=("surplus", "median"),
                                              net_MAE=("net", lambda v: v.abs().mean()), net_bias=("net", "mean"),
                                              demand_bias=("demand", "mean"), renewables_bias=("renewables", "mean"))
    M.to_csv(RESULTS / "80_monthly_surplus.csv")
    print("\n2. Month by month, surplus hours only (MW; forecast - actual):")
    print(M.round(0).to_string())

    # ---------------- 3. bias of our forecasts on surplus hours (74)
    P = m36.read(RESULTS / "74_predictions.csv.gz")
    sur = d["surplus"].reindex(P.index)
    rows = []
    for yr in range(2024, 2027):
        for bname, lo, hi in BANDS[1:]:
            k = (P.index.year == yr) & (sur > lo) & (sur <= hi)
            x = P[k.to_numpy()]
            if len(x) == 0:
                continue
            rows.append({"year": yr, "surplus size (MW)": bname, "hours": len(x),
                         **{f"bias {c}": (x[c] - x["actual"]).mean() for c in P.columns if c != "actual"}})
    B = pd.DataFrame(rows)
    B.to_csv(RESULTS / "80_model_bias.csv", index=False)
    print("\n3. Bias of our forecasts on surplus hours (MW; forecast - actual; positive = too high):")
    print(B.round(0).to_string(index=False))
    print("\nSaved results\\80_*.csv")


if __name__ == "__main__":
    main()
