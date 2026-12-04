r"""
38_what_matters.py  -  three questions from the presentation that were still open
------------------
Needs:    data\admie\prepared\admie_features.csv.gz   (33)
          data\admie\prepared\admie_hourly.csv.gz     (31)
          data\weather\prepared\weather_hourly.csv.gz (34)
          results\36_predictions.csv.gz               (36)
Produces: results\38_importance.csv     what drives demand / net load (per feature group)
          results\38_metrics.csv        MAE, RMSE, MAPE, WAPE per forecast (incl. "same hour last week")
          results\38_hot_days.csv       errors on the hottest days vs the rest
          plots\38_importance.png
          plots\38_hot_days.png

A) "What matters most? Hour of day, temperature, holidays?"
   This is a question about DEMAND itself, so the model here does NOT use ADMIE's forecast
   or past values (they would explain everything and hide the drivers). It sees only the
   calendar, holidays, a slow trend and the ACTUAL weather of the hour (ERA5). Using actual
   weather is fine here: we explain what moves demand, we do not forecast it.
   Two targets: demand (grid-metered load) and net load (demand - wind & solar).
   Model: gradient-boosted trees, trained Jan 2021 - Jun 2022, tested Jul 2022 - Sep 2023.
   Two measures per feature group (they answer slightly different questions):
     - permutation: shuffle the group in the test data -> how much worse does the model get?
       (what the trained model relies on)
     - drop & retrain: train again without the group -> how much worse?
       (what cannot be replaced by the other features; e.g. temperature is partly
        replaceable by time of year, so its drop-score is smaller than its permutation score)
     - permutation on public holidays only: holidays are few hours, so over the whole year
       they barely move the MAE; on the holidays themselves they matter much more.
   Caveat "Long-term trend": the test period lies after the training period, so trees cannot
   use the trend inside it (permutation ~0). Its drop-score measures the level shift between
   periods (energy crisis 2022, more rooftop solar), not a driver like temperature.

B) MAPE next to MAE / RMSE / WAPE (the presentation promised MAPE/RMSE).
   MAPE averages |error| / actual per hour, so hours with low net load (sunny middays) weigh
   much more. WAPE = sum|error| / sum(actual) does not have that problem -> our main %.

C) Heatwaves: are forecasts worse on the hottest days?
   Hot day = daily max of the population-weighted temperature in the top HOT_SHARE of days
   of the test period. Errors of ADMIE, bias-corrected ADMIE and our correction (from 36)
   on hot days vs all other days, with a day-block bootstrap interval of the difference.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor

from paths import PROJECT_DIR, ADMIE_FEATURES, ADMIE_HOURLY, PRED_36, WEATHER_HOURLY
from common import on_days, read

# ------------------------------------------------------------------ settings
DATA = PROJECT_DIR / "data"
FEATURES_FILE = ADMIE_FEATURES
HOURLY_FILE = ADMIE_HOURLY
WEATHER_FILE = WEATHER_HOURLY
PRED_FILE = PRED_36
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"

TRAIN_END = "2022-07-01"          # train before, test from here (same test period as 36)
TEST_END = "2023-10-01"
N_PERM = 5                        # shuffles per group
HOT_SHARE = 0.05                  # top 5% hottest days = "heatwave days"
N_BOOT = 2000
SEED = 42
SHOW_PLOTS = True

EASTER = ["2021-05-02", "2022-04-24", "2023-04-16"]
GROUPS = {                         # feature group -> columns
    "Hour of day": ["hour_sin", "hour_cos"],
    "Day of week": ["dow_sin", "dow_cos", "weekend"],
    "Time of year": ["doy_sin", "doy_cos", "summer_time"],
    "Holidays": ["holiday", "day_after_holiday", "day_before_holiday", "august_break",
                 "holy_week", "easter_week", "xmas_period", "bridge_day"],
    "Temperature": ["temperature_2m_w", "apparent_temperature_w", "relative_humidity_2m_w",
                    "hdh", "cdh"],
    "Sunshine & clouds": ["shortwave_radiation_mean", "direct_radiation_mean",
                          "cloud_cover_w", "sun_elevation", "sun_up"],
    "Wind": ["wind_speed_100m_windsites", "wind_speed_10m_w"],
    "Long-term trend": ["days_since_start"],
}
TARGETS = {"Demand": "load_scada", "Net load": "residual_actual"}
FORECASTS = {"ADMIE published": "ADMIE published",
             "ADMIE bias-corrected": "ADMIE bias-corrected (hour)",
             "Ours (ADMIE + correction)": "ENS     | cal+ADMIE"}



def hgb():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=50, l2_regularization=1.0, random_state=0)


# ------------------------------------------------------------------ A) what matters
def build_table():
    t = read(FEATURES_FILE)
    h = read(HOURLY_FILE)
    wx = read(WEATHER_FILE)
    idx = t.index
    day = idx.normalize()
    X = pd.DataFrame(index=idx)
    for c in ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend", "doy_sin", "doy_cos",
              "summer_time", "holiday", "day_after_holiday", "day_before_holiday", "august_break",
              "sun_elevation", "sun_up", "days_since_start"]:
        X[c] = t[c]
    easter = pd.to_datetime(EASTER)
    hol = set(idx[t["holiday"] == 1].normalize().unique())
    bridge = [d - pd.Timedelta(days=1) for d in hol if d.dayofweek == 1] + \
             [d + pd.Timedelta(days=1) for d in hol if d.dayofweek == 3]
    md = idx.strftime("%m-%d")
    X["holy_week"] = on_days(day, [e - pd.Timedelta(days=k) for e in easter for k in range(1, 7)]).astype(int)
    X["easter_week"] = on_days(day, [e + pd.Timedelta(days=k) for e in easter for k in range(0, 7)]).astype(int)
    X["xmas_period"] = ((md >= "12-24") | (md <= "01-06")).astype(int)
    X["bridge_day"] = on_days(day, bridge).astype(int)
    for c in ["temperature_2m_w", "apparent_temperature_w", "relative_humidity_2m_w", "hdh", "cdh",
              "shortwave_radiation_mean", "direct_radiation_mean", "cloud_cover_w",
              "wind_speed_100m_windsites", "wind_speed_10m_w"]:
        X[c] = wx[c].reindex(idx).to_numpy()
    Y = h[list(TARGETS.values())].reindex(idx)
    return X, Y


def importance(X, Y, rng):
    tr = X.index < pd.Timestamp(TRAIN_END)
    te = (X.index >= pd.Timestamp(TRAIN_END)) & (X.index < pd.Timestamp(TEST_END))
    rows = []
    for tname, col in TARGETS.items():
        ok = Y[col].notna().to_numpy()
        Xtr, ytr = X[tr & ok], Y.loc[tr & ok, col]
        Xte, yte = X[te & ok], Y.loc[te & ok, col]
        base_model = hgb().fit(Xtr, ytr)
        base = np.mean(np.abs(base_model.predict(Xte) - yte))
        print(f"  {tname:<9} model with all features: test MAE {base:6.0f} MW "
              f"(mean level {yte.mean():.0f} MW)")
        hol = (Xte["holiday"] == 1).to_numpy()              # public holidays only
        base_hol = np.mean(np.abs(base_model.predict(Xte[hol]) - yte[hol]))
        for g, cols in GROUPS.items():
            perm, perm_hol = [], []
            for _ in range(N_PERM):
                Xp = Xte.copy()
                order = rng.permutation(len(Xp))
                Xp[cols] = Xp[cols].to_numpy()[order]       # shuffle the group's rows together
                pr = base_model.predict(Xp)
                perm.append(np.mean(np.abs(pr - yte)))
                perm_hol.append(np.mean(np.abs(pr[hol] - yte[hol])))
            keep = [c for c in X.columns if c not in cols]
            m = hgb().fit(Xtr[keep], ytr)
            drop = np.mean(np.abs(m.predict(Xte[keep]) - yte))
            rows.append({"target": tname, "group": g, "mae_all": base,
                         "permutation_mw": np.mean(perm) - base,
                         "drop_retrain_mw": drop - base,
                         "permutation_mw_holidays_only": np.mean(perm_hol) - base_hol})
    imp = pd.DataFrame(rows)
    imp["permutation_pct_of_mae"] = 100 * imp["permutation_mw"] / imp["mae_all"]
    return imp


def plot_importance(imp):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)
    for ax, (tname, g) in zip(axes, imp.groupby("target", sort=False)):
        g = g.sort_values("permutation_mw")
        y = np.arange(len(g))
        ax.barh(y + 0.2, g["permutation_mw"], 0.4, label="shuffle the group")
        ax.barh(y - 0.2, g["drop_retrain_mw"], 0.4, label="drop the group and retrain")
        ax.set_yticks(y)
        ax.set_yticklabels(g["group"])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{tname}: extra error without each group")
        ax.set_xlabel("increase in MAE (MW)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "38_importance.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ B) metrics incl. MAPE
def metrics(P, y, h):
    preds = {k: P[v] for k, v in FORECASTS.items() if v in P}
    # "same hour last week": actual net load 7 days earlier (known at 12:00 of D-1)
    preds["Same hour last week (baseline)"] = h["residual_actual"].reindex(P.index - pd.Timedelta(days=7)).set_axis(P.index)
    rows = []
    for k, p in preds.items():
        d = pd.DataFrame({"p": p, "y": y}).dropna()
        e = d["p"] - d["y"]
        rows.append({"forecast": k, "MAE_MW": e.abs().mean(), "RMSE_MW": np.sqrt((e ** 2).mean()),
                     "MAPE_%": 100 * (e.abs() / d["y"].abs()).mean(),
                     "WAPE_%": 100 * e.abs().sum() / d["y"].abs().sum(),
                     "MAPE_%_hours_netload_below_2000MW": 100 * (e.abs() / d["y"].abs())[d["y"] < 2000].mean(),
                     "hours": len(d)})
    return pd.DataFrame(rows).sort_values("MAE_MW")


# ------------------------------------------------------------------ C) hot days
def hot_days(P, y, wx, rng):
    tmax = wx["temperature_2m_w"].groupby(wx.index.normalize()).max()
    tmax = tmax[(tmax.index >= P.index.min().normalize()) & (tmax.index <= P.index.max().normalize())]
    thr = tmax.quantile(1 - HOT_SHARE)
    # compare dates as text: robust to datetime-unit differences between pandas versions
    hot = set(tmax[tmax >= thr].index.strftime("%Y-%m-%d"))
    day = P.index.normalize()
    is_hot = np.asarray(P.index.strftime("%Y-%m-%d").isin(list(hot)))
    rows = []
    for k, v in FORECASTS.items():
        if v not in P:
            continue
        ae = (P[v] - y).abs()
        daily = pd.DataFrame({"ae": ae, "hot": is_hot}).groupby(day).agg(ae=("ae", "mean"), hot=("hot", "first")).dropna()
        a, b = daily.loc[daily.hot, "ae"].to_numpy(), daily.loc[~daily.hot, "ae"].to_numpy()
        diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(N_BOOT)]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"forecast": k, "hot_days": len(a), "MAE_hot": a.mean(), "MAE_other": b.mean(),
                     "diff": a.mean() - b.mean(), "ci_lo": lo, "ci_hi": hi,
                     "verdict": "clearly WORSE on hot days" if lo > 0 else
                                "clearly BETTER on hot days" if hi < 0 else "no clear difference"})
    hd = pd.DataFrame(rows)
    hot_list = tmax[tmax >= thr].sort_values(ascending=False)
    return hd, thr, hot_list


def plot_hot(hd, thr):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(hd))
    ax.bar(x - 0.2, hd["MAE_other"], 0.4, label="other days")
    ax.bar(x + 0.2, hd["MAE_hot"], 0.4, label=f"hottest {100 * HOT_SHARE:.0f}% of days (max ≥ {thr:.1f} °C)")
    ax.errorbar(x + 0.2, hd["MAE_hot"], yerr=[hd["diff"] - hd["ci_lo"], hd["ci_hi"] - hd["diff"]],
                fmt="none", color="k", capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(hd["forecast"], fontsize=8)
    ax.set_ylabel("MAE net load (MW)")
    ax.set_title("Are forecasts worse in heatwaves?")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "38_hot_days.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 200)

    print("A) What drives demand and net load (no ADMIE inputs, actual weather):")
    X, Y = build_table()
    imp = importance(X, Y, rng)
    imp.to_csv(RESULTS_DIR / "38_importance.csv", index=False)
    for tname, g in imp.groupby("target", sort=False):
        print(f"\n  {tname}: extra MAE (MW) when a group is missing")
        print(g.sort_values("permutation_mw", ascending=False)
              [["group", "permutation_mw", "permutation_pct_of_mae", "drop_retrain_mw",
                 "permutation_mw_holidays_only"]]
              .round(1).to_string(index=False))
    plot_importance(imp)

    if not PRED_FILE.exists():
        print(f"\n{PRED_FILE} not found: run 36_admie_error_model.py first (B and C skipped)")
        return
    P = read(PRED_FILE)
    y = P["actual"]
    h = read(HOURLY_FILE)

    print("\nB) Error measures, Jul 2022 - Sep 2023 (net load):")
    mt = metrics(P, y, h)
    mt.to_csv(RESULTS_DIR / "38_metrics.csv", index=False)
    print(mt.round(1).to_string(index=False))
    print("   MAPE weighs low-net-load hours (sunny middays) much more; WAPE is the fairer %.")

    print(f"\nC) Hottest {100 * HOT_SHARE:.0f}% of days vs the rest:")
    wx = read(WEATHER_FILE)
    hd, thr, hot_list = hot_days(P, y, wx, rng)
    hd.to_csv(RESULTS_DIR / "38_hot_days.csv", index=False)
    print(f"   hot day = daily max of population-weighted temperature >= {thr:.1f} °C")
    print("   hot days:", ", ".join(f"{d.date()} ({t:.1f})" for d, t in hot_list.items()))
    print(hd.round(1).to_string(index=False))
    plot_hot(hd, thr)
    print("\nSaved results\\38_*.csv and plots\\38_*.png")


if __name__ == "__main__":
    main()
