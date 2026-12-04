r"""
50_own_forecast.py  -  our OWN day-ahead net-load forecast, without ADMIE
---------------------------------------------------------------------------------------
Needs   : data\admie\prepared\admie_features.csv.gz (33)  and admie_hourly.csv.gz (31)
          data\weather\raw\<site>.json                (34: ERA5, the weather that happened)
          data\weather\raw_forecast\best_match\<site>_<yyyy-mm>.json (48: real weather forecasts)
          results\49_predictions.csv.gz               (49: ADMIE and our corrected forecast, to compare)
Writes  : results\50_scores.csv, results\50_compare.csv, results\50_per_month.csv,
          results\50_predictions.csv.gz, plots\50_mae_per_month.png

WHAT
  Can a forecast built only from public data, WITHOUT any ADMIE forecast, compete with ADMIE?
  Same rules as everywhere: made at 12:00 of D-1 for the 24 hours of D; past net load of D-2
  and older; weather of D = the REAL forecast issued ~48 h before (fc2). Test: April 2024 -
  October 2026, month by month, each month trained only on the months before it.
  Before April 2024 there are no archived forecasts: those training rows use ERA5 (as in 49).

  V1 simple : calendar + past net load + national average weather   (= the "no ADMIE" model of 49)
  V2 rich   : V1 + weather at every site separately + a wind-power curve per wind site + daily
              summaries of tomorrow's weather + a curtailment hint (how low midday net load went in
              the last week) + a slow trend (installed solar keeps growing)
  V3 rich, recent : V2 trained on the last TRAIN_DAYS days only (the grid changes fast)
  Each with Ridge, gradient-boosted trees (absolute error) and their average.
"""

import glob
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor

from paths import PROJECT_DIR
from common import in_period, load_script

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ settings
WF_START, WF_END = "2024-04-01", "2026-10-01"
FC_START = "2024-04-01"
TRAIN_DAYS = 730                      # V3: last two years only
PERIODS = {"whole Apr 2024 - Oct 2026": ("2024-04-01", "2026-10-31"), "Apr-Dec 2024": ("2024-04-01", "2024-12-31"),
           "2025": ("2025-01-01", "2025-12-31"), "Jan-Oct 2026": ("2026-01-01", "2026-10-31")}
WIND_SITES = ["evia", "thrace", "arcadia"]
DEMAND_SITES = ["athens", "thessaloniki", "patras", "larissa", "ioannina"]
SHOW_PLOTS = True
WX = PROJECT_DIR / "data" / "weather"
RESULTS, PLOTS = PROJECT_DIR / "results", PROJECT_DIR / "plots"

m36 = load_script("36_admie_error_model.py")


def hgb_big():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=700, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=1.0,
                                         random_state=0)


# ------------------------------------------------------------------ weather per site
def to_local(h, cols):
    df = pd.DataFrame({c: h[c] for c in cols if c in h}, index=pd.to_datetime(h["time"]).tz_localize("UTC")).astype(float)
    rad = [c for c in df if "radiation" in c]
    df[rad] = df[rad].shift(-1)                                  # as 34/48: value at 13:00 covers 12-13
    df.index = df.index.tz_convert("Europe/Athens").tz_localize(None)
    return df.groupby(level=0).mean()


def site_weather(site, variables):
    """one column per variable: ERA5 before FC_START (training only), real forecast fc2 after"""
    era = to_local(json.loads((WX / "raw" / f"{site}.json").read_text(encoding="utf-8"))["hourly"], variables)
    parts = []
    for f in sorted(glob.glob(str(WX / "raw_forecast" / "best_match" / f"{site}_*.json"))):
        h = json.loads(Path(f).read_text(encoding="utf-8"))["hourly"]
        parts.append(to_local(h, [v + "_previous_day2" for v in variables]))
    fc = pd.concat(parts)
    fc = fc[~fc.index.duplicated()]
    fc.columns = [c.replace("_previous_day2", "") for c in fc.columns]
    out = era[era.index < pd.Timestamp(FC_START)]
    out = pd.concat([out, fc[fc.index >= pd.Timestamp(FC_START)]])
    out = out[~out.index.duplicated()].sort_index()
    out.columns = [f"{site}_{c}" for c in out.columns]
    return out


def wind_power(v_kmh):
    """rough wind-turbine curve: nothing below ~11 km/h, full output from ~45 km/h"""
    return np.clip((v_kmh - 11) / (45 - 11), 0, 1) ** 3


# ------------------------------------------------------------------ features
def build(y, F, P):
    idx = y.index
    day = idx.normalize()
    t = m36.read(m36.FEATURES_FILE)
    base = [c for c in t.columns if c not in ("target", "admie", "admie_load", "admie_res", "days_since_start")]
    past = t[base].reindex(idx)
    cal_extra = F[[c for c in F if c not in t.columns]]

    # V1 weather: national averages (same as 49)
    fcagg = m36.read(WX / "prepared" / "weather_forecast_hourly.csv.gz")
    early = idx < pd.Timestamp(FC_START)
    agg = pd.DataFrame(index=idx)
    for v in ["temperature_2m_w", "shortwave_radiation_mean", "wind_speed_100m_windsites", "cloud_cover_w"]:
        agg[f"{v}_D"] = np.where(early, P[v].reindex(idx).to_numpy(), fcagg[f"{v}_fc2"].reindex(idx).to_numpy())
    agg["wx_is_forecast"] = (~early).astype(int)

    # V2 extras
    sites = [site_weather(s, ["wind_speed_100m"]) for s in WIND_SITES] + \
            [site_weather(s, ["temperature_2m", "shortwave_radiation", "cloud_cover", "wind_speed_100m"]) for s in DEMAND_SITES]
    S = pd.concat(sites, axis=1).reindex(idx)
    for s in WIND_SITES:
        S[f"{s}_windpower"] = wind_power(S[f"{s}_wind_speed_100m"])
    S["windpower_mean"] = S[[f"{s}_windpower" for s in WIND_SITES]].mean(axis=1)
    D = pd.DataFrame(index=idx)                                     # tomorrow's weather, whole-day summaries
    g = lambda col, how: S[col].groupby(day).transform(how)
    D["day_windpower_mean"] = g("windpower_mean", "mean")
    D["day_windpower_max"] = g("windpower_mean", "max")
    D["day_temp_max_athens"] = g("athens_temperature_2m", "max")
    D["day_temp_min_athens"] = g("athens_temperature_2m", "min")
    D["day_rad_sum_mean"] = S[[f"{s}_shortwave_radiation" for s in DEMAND_SITES]].mean(axis=1).groupby(day).transform("sum")
    D["day_cloud_mean"] = S[[f"{s}_cloud_cover" for s in DEMAND_SITES]].mean(axis=1).groupby(day).transform("mean")

    # curtailment hint and trend, from public past data only
    h = m36.read(m36.HOURLY_FILE)
    net = h["residual_actual"]
    mid = net[(net.index.hour >= 11) & (net.index.hour <= 15)]
    mid_day = mid.groupby(mid.index.normalize()).mean()
    C = pd.DataFrame(index=idx)
    C["midday_mean_2_8"] = np.nanmean(np.column_stack([mid_day.reindex(day - pd.Timedelta(days=k)).to_numpy()
                                                       for k in range(2, 9)]), axis=1)
    C["midday_min_2_8"] = np.nanmin(np.column_stack([mid_day.reindex(day - pd.Timedelta(days=k)).to_numpy()
                                                     for k in range(2, 9)]), axis=1)
    C["days_since_start"] = (day - pd.Timestamp("2021-01-01")).days

    V1 = pd.concat([past, cal_extra, agg], axis=1)
    V2 = pd.concat([V1, S, D, C], axis=1)
    return V1, V2


# ------------------------------------------------------------------ walk-forward (optional training window)
def wf(X, y, make, fill_median, window_days=None):
    idx = X.index
    out = []
    for m in pd.date_range(WF_START, WF_END, freq="MS"):
        tr = (idx < m) & y.notna().to_numpy()
        if window_days:
            tr &= idx >= m - pd.Timedelta(days=window_days)
        te = (idx >= m) & (idx < m + pd.offsets.MonthBegin(1))
        Xtr, Xte = X[tr], X[te]
        if fill_median:
            med = Xtr.median()
            Xtr, Xte = Xtr.fillna(med).fillna(0), Xte.fillna(med).fillna(0)
        mdl = make().fit(Xtr, y[tr])
        out.append(pd.Series(mdl.predict(Xte), idx[te]))
    return pd.concat(out)



def main():
    RESULTS.mkdir(exist_ok=True)
    PLOTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    y, adm, F, A, W, P = m36.build_features()
    V1, V2 = build(y, F, P)
    print(f"features: V1 {V1.shape[1]}, V2 {V2.shape[1]}; test {WF_START[:7]} -> {WF_END[:7]}")

    prev = m36.read(RESULTS / "49_predictions.csv.gz")
    prev.columns = [c.strip() for c in prev.columns]
    wf_idx = y.index[(y.index >= pd.Timestamp(WF_START))]
    preds = {"ADMIE published": adm.loc[wf_idx], "Ours: ADMIE corrected (49)": prev["ENS     | cal+ADMIE".strip()].reindex(wf_idx)}
    for name, X, win in [("V1 simple", V1, None), ("V2 rich", V2, None), ("V3 rich, last 2 years", V2, TRAIN_DAYS)]:
        t0 = time.time()
        r = wf(X, y, m36.ridge, True, win)
        g = wf(X, y, hgb_big, False, win)
        preds[f"{name} | Ridge"], preds[f"{name} | trees"], preds[f"{name} | average"] = r, g, (r + g) / 2
        print(f"  {name:<24} {time.time() - t0:5.0f} s")

    Pdf = pd.DataFrame(preds)
    yy = y.reindex(Pdf.index)
    Pdf.assign(actual=yy).to_csv(RESULTS / "50_predictions.csv.gz", compression="gzip")
    pd.set_option("display.width", 220)

    rows = []
    for pname, p in PERIODS.items():
        sc = m36.scores(in_period(Pdf, p), in_period(yy, p))
        for model, r in sc.iterrows():
            rows.append({"period": pname, "model": model, **r.to_dict()})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "50_scores.csv", index=False)
    tab = S.pivot(index="model", columns="period", values="MAE")[list(PERIODS)]
    print("\nMAE (MW of net load per hour), lower is better:")
    print(tab.loc[list(Pdf.columns)].round(1).to_string())

    own = [k for k in Pdf if k.startswith("V")]
    whole = PERIODS["whole Apr 2024 - Oct 2026"]
    best = min(own, key=lambda k: (in_period(Pdf[k], whole) - in_period(yy, whole)).abs().mean())
    print(f"\nBest of our own (lowest MAE over the whole test period): {best}")
    print("  (picked on the test period itself, so its score is a little optimistic; compare the variants by\n"
          "   their averages too, which were not picked)")
    rows = []
    for other in ["ADMIE published", "Ours: ADMIE corrected (49)", "V1 simple | average"]:
        if other == best:
            continue
        for pname, p in PERIODS.items():
            d, lo, hi, v = m36.boot_diff(in_period(Pdf[best], p), in_period(Pdf[other], p), in_period(yy, p), rng)
            rows.append({"comparison": f"{best} vs {other}", "period": pname, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "50_compare.csv", index=False)
    print("\nDifferences in MAE (first minus second; negative = ours is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    # where does it lose? by hour of day, whole period
    e = Pdf[[best, "ADMIE published"]].sub(yy, axis=0).abs()
    byh = e.groupby(e.index.hour).mean().round(0)
    print("\nMAE by hour of day (whole test period):")
    print(byh.T.to_string())

    pm = Pdf.sub(yy, axis=0).abs().groupby(Pdf.index.to_period("M")).mean()
    pm.to_csv(RESULTS / "50_per_month.csv")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for k in ["ADMIE published", "Ours: ADMIE corrected (49)", "V1 simple | average", best]:
        ax.plot(pm.index.to_timestamp(), pm[k], marker="o", lw=2 if k == best else 1.2, label=k)
    ax.set_ylabel("MAE net load (MW)")
    ax.set_title("Our own forecast without ADMIE vs ADMIE, April 2024 - October 2026")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "50_mae_per_month.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print("\nSaved results\\50_*.csv, results\\50_predictions.csv.gz, plots\\50_mae_per_month.png")


if __name__ == "__main__":
    main()
