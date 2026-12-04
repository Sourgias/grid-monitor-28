r"""
49_extension_2024_26.py  -  does our forecast hold up on new years, and does REAL weather help?
---------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared\admie_features.csv.gz        (33, run again after 31 for 2021-2026)
          data\admie\prepared\admie_hourly.csv.gz          (31)
          data\weather\prepared\weather_hourly.csv.gz      (34: ERA5 = the weather that happened)
          data\weather\prepared\weather_forecast_hourly.csv.gz (48: real day-ahead weather forecasts)
Writes  : results\49_scores.csv            MAE / RMSE / WAPE per model, per period
          results\49_compare.csv           day-block bootstrap of the key differences
          results\49_per_month.csv         MAE per model per month
          results\49_bias_year_hour.csv    ADMIE's mean (forecast - actual) by year and hour of day
          results\49_predictions.csv.gz    hourly predictions of every model
          plots\49_mae_per_month.png

WHAT
  1. The final model of 36 ("Ours" = average of Ridge and gradient-boosted trees on calendar, holidays,
     ADMIE's forecasts and ADMIE's recent errors) on a period it has never seen: April 2024 -
     October 2026, walk-forward month by month, trained on everything before each month (from 2021).
     Nothing was tuned on these months: same features and settings as 36.
  2. The same model + weather of day D, three ways:
       fc2  = the real forecast issued ~48 h before (older than 12:00 of D-1 for every hour) -> FAIR
       fc1  = the real forecast issued ~24 h before (newer than 12:00 for the evening hours)  -> a bit optimistic
       ERA5 = the weather that actually happened                                            -> UPPER BOUND
     Real forecasts exist only from 1 April 2024 (Open-Meteo Previous Runs archive). For the training
     months before that, the weather columns hold ERA5 (the best that exists); a flag column tells the
     model which rows are forecasts. Test months always use the real forecast.
  3. A forecast from scratch WITHOUT ADMIE (calendar, past values, real weather forecast fc2):
     the honest version of the "can we do without ADMIE?" question of 35.
  4. ADMIE's systematic offset by year and hour: did it change in 2024-26?

Forecast moment: 12:00 of D-1, as in 33 and 36 (actuals of D-2 and older; ISP1 _01 published 09:20).
"""

import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from paths import PROJECT_DIR
from common import in_period, load_script

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ settings
WF_START, WF_END = "2024-04-01", "2026-10-01"     # first and last test month
FC_START = "2024-04-01"                           # first day with archived weather forecasts
PERIODS = {"whole Apr 2024 - Oct 2026": ("2024-04-01", "2026-10-31"),
           "Apr-Dec 2024": ("2024-04-01", "2024-12-31"),
           "2025": ("2025-01-01", "2025-12-31"),
           "Jan-Oct 2026": ("2026-01-01", "2026-10-31")}
FC_FILE = PROJECT_DIR / "data" / "weather" / "prepared" / "weather_forecast_hourly.csv.gz"
FC_VARS = ["temperature_2m_w", "shortwave_radiation_mean", "wind_speed_100m_windsites", "cloud_cover_w"]
RUN_FC1 = True            # the slightly optimistic forecast (costs ~1/5 of the run time)
RUN_SCRATCH = True        # the forecast without ADMIE
SHOW_PLOTS = True
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"

# the functions and settings of 36 are reused as they are (same features, same models)
m36 = load_script("36_admie_error_model.py")
m36.WF_START, m36.WF_END = WF_START, WF_END       # months() of 36 reads these

OURS = "ENS     | cal+ADMIE"
BIAS = "ADMIE bias-corrected (hour)"



def weather_block(idx, src, tag):
    """weather of day D at each hour. src: real forecasts (tag fc1/fc2) or ERA5 (tag None).
    Before FC_START there are no archived forecasts: ERA5 is used there (training rows only)."""
    era = src["era"]
    W = pd.DataFrame(index=idx)
    for v in FC_VARS:
        e = era[v].reindex(idx)
        if tag is None:
            W[f"{v}_D"] = e.to_numpy()
        else:
            f = src["fc"][f"{v}_{tag}"].reindex(idx)
            early = idx < pd.Timestamp(FC_START)
            W[f"{v}_D"] = np.where(early, e.to_numpy(), f.to_numpy())
    if tag is not None:
        W["wx_is_forecast"] = (idx >= pd.Timestamp(FC_START)).astype(int)
    return W


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(m36.SEED)
    y, adm, F, A, W_fair, P = m36.build_features()
    idx = y.index
    print(f"Table {idx.min().date()} -> {idx.max().date()}; walk-forward {WF_START[:7]} -> {WF_END[:7]} "
          f"({len(m36.months())} months)")
    if idx.max() < pd.Timestamp(WF_END):
        raise SystemExit("The feature table stops before the test period: run 33 again (after 31) first.")
    src = {"era": P, "fc": m36.read(FC_FILE)}
    print(f"weather forecasts: {src['fc'].index.min()} -> {src['fc'].index.max()}")

    wf_idx = idx[idx >= pd.Timestamp(WF_START)]
    preds = {"ADMIE published": adm.loc[wf_idx], BIAS: m36.wf_bias_corrected(y, adm)}

    sets = {"cal+ADMIE": [F, A],
            "cal+ADMIE+WX fc2 (real forecast)": [F, A, weather_block(idx, src, "fc2")]}
    if RUN_FC1:
        sets["cal+ADMIE+WX fc1 (optimistic)"] = [F, A, weather_block(idx, src, "fc1")]
    sets["cal+ADMIE+WX ERA5 (upper bound)"] = [F, A, weather_block(idx, src, None)]
    for name, parts in sets.items():
        X = pd.concat(parts, axis=1)
        t0 = time.time()
        r = m36.wf_model(X, y, adm, m36.ridge, fill_median=True)
        g = m36.wf_model(X, y, adm, m36.hgb_ae, fill_median=False)
        preds[f"Ridge   | {name}"], preds[f"HGB-AE  | {name}"], preds[f"ENS     | {name}"] = r, g, (r + g) / 2
        print(f"  {name:<36} {time.time() - t0:5.0f} s")

    if RUN_SCRATCH:                                       # no ADMIE at all
        t = m36.read(m36.FEATURES_FILE)
        base = [c for c in t.columns if c not in ("target", "admie", "admie_load", "admie_res", "days_since_start")]
        Xs = pd.concat([t[base].reindex(idx), F[[c for c in F if c not in t.columns]],
                        weather_block(idx, src, "fc2")], axis=1)
        zero = pd.Series(0.0, index=idx)
        t0 = time.time()
        r = m36.wf_model(Xs, y, zero, m36.ridge, fill_median=True)
        g = m36.wf_model(Xs, y, zero, m36.hgb_ae, fill_median=False)
        preds["ENS     | no ADMIE: cal+past+WX fc2"] = (r + g) / 2
        print(f"  {'no ADMIE: cal+past+WX fc2':<36} {time.time() - t0:5.0f} s")

    Pdf = pd.DataFrame(preds)
    yy = y.reindex(Pdf.index)
    Pdf.assign(actual=yy).to_csv(RESULTS_DIR / "49_predictions.csv.gz", compression="gzip")
    pd.set_option("display.width", 220)

    # ---------------- scores per period
    rows = []
    for pname, p in PERIODS.items():
        sc = m36.scores(in_period(Pdf, p), in_period(yy, p))
        for model, r in sc.iterrows():
            rows.append({"period": pname, "model": model.strip(), **r.to_dict()})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS_DIR / "49_scores.csv", index=False)
    show = ["ADMIE published", BIAS] + [k.strip() for k in Pdf if k.startswith("ENS")]
    tab = S[S["model"].isin(show)].pivot(index="model", columns="period", values="MAE").reindex(show)
    print("\nMAE (MW of net load per hour):")
    print(tab[list(PERIODS)].round(1).to_string())

    # ---------------- the key differences, with day-block bootstrap
    fc2, fc1, era = "ENS     | cal+ADMIE+WX fc2 (real forecast)", "ENS     | cal+ADMIE+WX fc1 (optimistic)", \
                    "ENS     | cal+ADMIE+WX ERA5 (upper bound)"
    pairs = [(OURS, BIAS, "ours vs ADMIE minus its usual offset"),
             ("ADMIE published", BIAS, "ADMIE published vs minus its offset"),
             (fc2, OURS, "real weather forecast added to ours"),
             (era, OURS, "perfect weather added to ours (upper bound)")]
    if RUN_FC1:
        pairs.insert(3, (fc1, OURS, "optimistic weather forecast added to ours"))
    if RUN_SCRATCH:
        pairs.append(("ENS     | no ADMIE: cal+past+WX fc2", "ADMIE published", "no ADMIE (real weather) vs ADMIE"))
    rows = []
    for a, b, what in pairs:
        for pname, p in PERIODS.items():
            d, lo, hi, v = m36.boot_diff(in_period(Pdf[a], p), in_period(Pdf[b], p), in_period(yy, p), rng)
            rows.append({"comparison": what, "period": pname, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS_DIR / "49_compare.csv", index=False)
    print("\nDifferences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    # ---------------- per month
    pm = Pdf.sub(yy, axis=0).abs().groupby(Pdf.index.to_period("M")).mean()
    pm.to_csv(RESULTS_DIR / "49_per_month.csv")

    # ---------------- ADMIE's offset by year and hour (all years 2022-2026)
    h = m36.read(m36.HOURLY_FILE)
    e = (h["residual_fc"] - h["residual_actual"]).dropna()
    e = e[e.index >= "2022-01-01"]
    by = e.groupby([e.index.year, e.index.hour]).mean().unstack()
    by.to_csv(RESULTS_DIR / "49_bias_year_hour.csv")
    mae_y = e.abs().groupby(e.index.year).mean()
    mid = e[(e.index.hour >= 11) & (e.index.hour <= 15)].groupby(lambda t: t.year).mean()
    night = e[(e.index.hour >= 0) & (e.index.hour <= 5)].groupby(lambda t: t.year).mean()
    print("\nADMIE, mean (forecast - actual) net load, MW, by year: night 00-05h, midday 11-15h, and MAE")
    print(pd.DataFrame({"night offset": night, "midday offset": mid, "MAE": mae_y}).round(0).to_string())
    print("  (a midday offset growing more negative = more net load than forecast at midday,\n"
          "   e.g. solar output that was forecast but not delivered to the grid: curtailment)")

    # ---------------- plot
    keys = ["ADMIE published", BIAS, OURS, fc2, era]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for k in keys:
        if k in pm:
            ax.plot(pm.index.to_timestamp(), pm[k], marker="o", lw=1.8 if k == OURS else 1.1,
                    ls=":" if "ERA5" in k else "-", label=k.strip())
    ax.set_ylabel("MAE net load (MW)")
    ax.set_title("April 2024 - October 2026: monthly walk-forward MAE (never used to build the model)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "49_mae_per_month.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print("\nSaved results\\49_*.csv, results\\49_predictions.csv.gz, plots\\49_mae_per_month.png")


if __name__ == "__main__":
    main()
