r"""
52_combine.py  -  combine our two forecasts, hour by hour
------------------------------------------------------------------------
Needs   : results\50_predictions.csv.gz   (50: ADMIE, ADMIE minus its offset is rebuilt here,
                                           our ADMIE correction from 49, our own forecast)
          data\admie\prepared\admie_hourly.csv.gz (31)
Writes  : results\52_scores.csv  (MAE, RMSE, R2, WAPE, MAPE, bias, 90th percentile, worst hour, skill)
          results\52_compare.csv, results\52_weights.csv

WHY
  "ADMIE corrected" (36/49) starts from ADMIE's forecast: very good at night and in the evening.
  "Own" (50, V2 trees) uses no ADMIE at all: better at midday, where curtailment matters.
  Blend:  forecast = w_h * ADMIE corrected + (1 - w_h) * own,   one weight w_h per hour of day.
  For each test month, the 24 weights are chosen on the months BEFORE it (the lowest MAE on a grid
  0, 0.05, ..., 1), then used on that month. The first months only serve as history: the test
  starts at EVAL_START. Nothing is chosen on the month it is scored on.

WHAT WE CAN CLAIM
  We measure how close each forecast gets to what the grid meters record (SCADA net load).
  ADMIE's published forecast may count things the meters don't, so "ADMIE published" is not a fair
  measure of ADMIE's skill; "ADMIE minus its usual offset" (its average gap at each hour, learned
  from the past) is the fairer comparison. Both are reported.
"""


import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

EVAL_START = "2024-07-01"     # 3 months of history (Apr-Jun 2024) before the first blended month
OWN = "V2 rich | trees"
CORR = "Ours: ADMIE corrected (49)"
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
RESULTS = PROJECT_DIR / "results"
PERIODS = {"Jul 2024 - Oct 2026": ("2024-07-01", "2026-10-31"), "Jul-Dec 2024": ("2024-07-01", "2024-12-31"),
           "2025": ("2025-01-01", "2025-12-31"), "Jan-Oct 2026": ("2026-01-01", "2026-10-31")}

m36 = load_script("36_admie_error_model.py")


def metrics(f, y):
    """all the usual error measures for one forecast f against what the grid meters recorded (y)"""
    d = pd.DataFrame({"f": f, "y": y}).dropna()
    e = d["f"] - d["y"]
    ae = e.abs()
    big = d["y"].abs() >= 1000                       # MAPE only where net load is not tiny (see below)
    return {"MAE (MW)": ae.mean(),
            "RMSE (MW)": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum(),
            "WAPE (%)": 100 * ae.sum() / d["y"].abs().sum(),
            "MAPE (%), hours >= 1000 MW": 100 * (ae[big] / d["y"][big].abs()).mean(),
            "Bias (MW)": e.mean(),
            "90% of hours within (MW)": ae.quantile(0.9),
            "Worst hour (MW)": ae.max(),
            "hours": len(d)}



def best_weights(c, o, y):
    """per hour of day: the weight on c that gives the lowest MAE of w*c + (1-w)*o"""
    w = {}
    for hr in range(24):
        m = (c.index.hour == hr)
        cc, oo, yy = c[m].to_numpy(), o[m].to_numpy(), y[m].to_numpy()
        maes = [np.nanmean(np.abs(g * cc + (1 - g) * oo - yy)) for g in GRID]
        w[hr] = GRID[int(np.nanargmin(maes))]
    return pd.Series(w)


def main():
    P = m36.read(RESULTS / "50_predictions.csv.gz")
    P.columns = [c.strip() for c in P.columns]
    y = P["actual"]
    ok = P[[CORR, OWN, "ADMIE published"]].notna().all(axis=1) & y.notna()
    P, y = P[ok], y[ok]

    # ADMIE minus its usual offset (per hour, learned on the past only), rebuilt on the full history
    yfull, admfull, *_ = m36.build_features()
    m36.WF_START, m36.WF_END = P.index.min().strftime("%Y-%m-01"), P.index.max().strftime("%Y-%m-01")
    bias = m36.wf_bias_corrected(yfull, admfull).reindex(P.index)

    blend, W = [], {}
    for m in pd.date_range(EVAL_START, P.index.max(), freq="MS"):
        hist = P.index < m
        te = (P.index >= m) & (P.index < m + pd.offsets.MonthBegin(1))
        if not te.any():
            continue
        w = best_weights(P.loc[hist, CORR], P.loc[hist, OWN], y[hist])
        W[m.strftime("%Y-%m")] = w
        wt = P.index[te].hour.map(w).to_numpy()
        blend.append(pd.Series(wt * P.loc[te, CORR].to_numpy() + (1 - wt) * P.loc[te, OWN].to_numpy(), P.index[te]))
    blend = pd.concat(blend)
    Wdf = pd.DataFrame(W).T
    Wdf.to_csv(RESULTS / "52_weights.csv")

    F = pd.DataFrame({"ADMIE published": P["ADMIE published"], "ADMIE minus its usual offset": bias,
                      "Own (no ADMIE)": P[OWN], "ADMIE corrected": P[CORR], "Blend (hour by hour)": blend}).dropna()
    yy = y.reindex(F.index)
    rows = []
    for pname, p in PERIODS.items():
        yp = in_period(yy, p)
        for model in F:
            rows.append({"period": pname, "model": model, **metrics(in_period(F[model], p), yp)})
    S = pd.DataFrame(rows)
    for ref, col in [("ADMIE published", "Skill vs ADMIE published (%)"),
                     ("ADMIE minus its usual offset", "Skill vs ADMIE minus offset (%)")]:
        base = S[S["model"] == ref].set_index("period")["MAE (MW)"]
        S[col] = 100 * (1 - S["MAE (MW)"] / S["period"].map(base))
    S.to_csv(RESULTS / "52_scores.csv", index=False)
    pd.set_option("display.width", 240)
    whole = list(PERIODS)[0]
    print(f"All measures, {whole}, against what the grid meters recorded (net load, MW):")
    print(S[S["period"] == whole].drop(columns=["period"]).set_index("model").round(2).T.to_string())
    print("  MAE   = average miss per hour.             RMSE = like MAE but big misses count more.")
    print("  R2    = share of the hour-to-hour variation explained (1 = perfect).")
    print("  WAPE  = total miss / total net load.       MAPE = average % miss per hour; left out for hours\n"
          "          under 1,000 MW, where a small miss becomes a huge % (sunny middays).")
    print("  Bias  = average (forecast - actual): negative = forecast too low on average.")
    print("  Skill = how much smaller the MAE is than the reference, in %.")
    print("\nMAE by period (MW):")
    print(S.pivot(index="model", columns="period", values="MAE (MW)")[list(PERIODS)].loc[list(F.columns)].round(1).to_string())
    print("\nRMSE by period (MW):")
    print(S.pivot(index="model", columns="period", values="RMSE (MW)")[list(PERIODS)].loc[list(F.columns)].round(1).to_string())

    rng = np.random.default_rng(42)
    rows = []
    for a, b in [("Blend (hour by hour)", "ADMIE corrected"), ("Blend (hour by hour)", "ADMIE minus its usual offset"),
                 ("Own (no ADMIE)", "ADMIE minus its usual offset"), ("ADMIE corrected", "ADMIE minus its usual offset")]:
        for pname, p in PERIODS.items():
            d, lo, hi, v = m36.boot_diff(in_period(F[a], p), in_period(F[b], p), in_period(yy, p), rng)
            rows.append({"comparison": f"{a} vs {b}", "period": pname, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "52_compare.csv", index=False)
    print("\nDifferences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    print("\nWeight on 'ADMIE corrected' by hour (1 = only ADMIE corrected, 0 = only our own), "
          "as chosen for the last month:")
    print(Wdf.iloc[-1].to_frame("weight").T.to_string())
    print("\nAverage weight by hour over all months:")
    print(Wdf.mean().round(2).to_frame("mean weight").T.to_string())
    print("\nSaved results\\52_scores.csv, 52_compare.csv, 52_weights.csv")


if __name__ == "__main__":
    main()
