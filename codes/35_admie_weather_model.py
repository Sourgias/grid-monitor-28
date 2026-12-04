r"""
35_admie_weather_model.py  -  what does WEATHER add to the day-ahead residual-load forecast?
-------------------------------------------------------------------------------------------------------
Reads   : data\admie\prepared\admie_features.csv.gz   (made by 33: features known at noon of D-1)
          data\weather\prepared\weather_hourly.csv.gz (made by 34)
Writes  : results\35_holdout.csv               one test period Apr-Sep 2023 (as in 33)
          results\35_walkforward.csv           monthly walk-forward, all models
          results\35_walkforward_per_month.csv
          plots\35_mae_by_config.png, plots\35_walkforward_months.png

Same setting as 33: forecast issued at 12:00 of day D-1 for the 24 hours of day D, target = residual
load (load - RES), same Ridge / HistGradientBoosting settings. Two evaluations ("temporal hold-outs"):
  holdout      : train = everything before Apr 2023, test = Apr - Sep 2023 (comparable with 33)
  walk-forward : for every month M from WF_START: train = everything before M, test = month M
                 (a month is skipped if there are fewer than MIN_TRAIN_DAYS of training data)

Weather versions (honest about what is known at 12:00 of D-1):
  fair      : only weather ALREADY OBSERVED at issue time (same hour of D-2, morning of D-1, D-2 daily
              values). A real forecaster could do exactly this. -> the result we can claim.
  forecast~ : actual weather of day D + random errors of a typical day-ahead weather forecast
              (sizes in FORECAST_ERROR are ASSUMPTIONS). -> realistic estimate, not a measurement.
  perfect   : actual weather of day D ("perfect weather forecast"). -> optimistic UPPER BOUND only.
  (Free archives of real day-ahead weather forecasts start in Jan 2024, after our period.)

"+ ADMIE" models also get ADMIE's published day-ahead forecasts (residual, load, RES) as inputs, i.e.
we post-process ADMIE's forecast; this assumes it is published by the issue time.
"trend" models also get days_since_start (rooftop PV grows every month).
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paths import PROJECT_DIR, ADMIE_FEATURES, WEATHER_HOURLY
from common import at

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings
ISSUE_HOUR = 12                       # same as 33
TEST_START = "2023-04-01"             # holdout, same as 33
WF_START = "2022-07-01"               # first walk-forward test month
MIN_TRAIN_DAYS = 180                  # walk-forward: skip months with less training data than this
RUN_TREND = True                      # also test the trend feature in walk-forward (slower)
SEEDS_HOLDOUT = [0, 1, 2]             # simulated forecast errors: averaged over 3 draws (1 in walk-forward)
FORECAST_ERROR = {                    # ASSUMED day-ahead weather-forecast errors (standard deviations)
    "temperature": {"day": 1.5, "hour": 0.5},          # degrees C
    "radiation":   {"day": 0.15, "hour": 0.10},        # relative
    "wind":        {"day": 5.0, "hour": 3.0},          # km/h (Open-Meteo wind is in km/h)
    "cloud":       {"day": 15.0, "hour": 10.0},        # percentage points
}

FEATURES_FILE = ADMIE_FEATURES
WEATHER_FILE = WEATHER_HOURLY
RESULTS = PROJECT_DIR / "results"
PLOTS = PROJECT_DIR / "plots"
RESULTS.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

KIND = {"temperature_2m_w": "temperature", "apparent_temperature_w": "temperature",
        "temp_athens": "temperature", "temp_thessaloniki": "temperature",
        "shortwave_radiation_mean": "radiation", "direct_radiation_mean": "radiation",
        "diffuse_radiation_mean": "radiation",
        "wind_speed_100m_windsites": "wind", "wind_speed_10m_w": "wind", "cloud_cover_w": "cloud"}
EXTRA_COLS = ["target", "admie", "admie_load", "admie_res", "days_since_start"]
CONFIGS = ["no weather", "fair weather", "forecast~ weather", "perfect weather"]
NAIVE, ADMIE_PUB, ADMIE_COR = "seasonal naive (same hour, 7 days ago)", "ADMIE (as published)", "ADMIE (bias-corrected)"



def scores(y, yhat):
    ok = ~np.isnan(yhat) & ~np.isnan(y)
    return {"MAE (MW)": mean_absolute_error(y[ok], yhat[ok]),
            "RMSE (MW)": np.sqrt(mean_squared_error(y[ok], yhat[ok])),
            "MAE % of mean": mean_absolute_error(y[ok], yhat[ok]) / np.mean(np.abs(y[ok])) * 100}


def make_model(name):                                  # identical to 33
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=42)


# ---------------------------------------------------------------- 1. load
table = pd.read_csv(FEATURES_FILE, index_col=0, parse_dates=True).sort_index()
BASE_FEATURES = [c for c in table.columns if c not in EXTRA_COLS]
for c in ("admie_load", "admie_res", "days_since_start"):      # tables made by an older 33
    if c not in table:
        table[c] = np.nan if c != "days_since_start" else (table.index.normalize() - table.index.min().normalize()).days
wx = pd.read_csv(WEATHER_FILE, index_col=0, parse_dates=True).sort_index()
wx = wx[~wx.index.duplicated()]
idx, day = table.index, table.index.normalize()
y = table["target"].to_numpy()
print(f"table: {len(table)} rows ({idx.min().date()} -> {idx.max().date()}), {len(BASE_FEATURES)} features of 33")
print(f"weather: {wx.index.min().date()} -> {wx.index.max().date()}, hours of the table with weather: "
      f"{wx['temperature_2m_w'].reindex(idx).notna().mean():.1%}")


# ---------------------------------------------------------------- 2. weather features
def same_day_features(w):
    f = pd.DataFrame(index=idx)
    for c in KIND:
        f[f"wx_{c}"] = at(w[c], idx)
    f["wx_hdh"] = (16 - f["wx_temperature_2m_w"]).clip(lower=0)
    f["wx_cdh"] = (f["wx_temperature_2m_w"] - 24).clip(lower=0)
    t = w["temperature_2m_w"].groupby(w.index.normalize())
    f["wx_temp_day_mean"], f["wx_temp_day_max"] = at(t.mean(), day), at(t.max(), day)
    f["wx_rad_day_mean"] = at(w["shortwave_radiation_mean"].groupby(w.index.normalize()).mean(), day)
    f["wx_wind_day_mean"] = at(w["wind_speed_100m_windsites"].groupby(w.index.normalize()).mean(), day)
    return f


def fair_features(w):
    f = pd.DataFrame(index=idx)
    for c in ["temperature_2m_w", "shortwave_radiation_mean", "wind_speed_100m_windsites", "cloud_cover_w"]:
        f[f"wxf_{c}_d2"] = at(w[c], idx - pd.Timedelta(days=2))
        m = w[c][w[c].index.hour < ISSUE_HOUR]
        f[f"wxf_{c}_morning_d1"] = at(m.groupby(m.index.normalize()).mean(), day - pd.Timedelta(days=1))
    t = w["temperature_2m_w"].groupby(w.index.normalize())
    f["wxf_temp_day_mean_d2"] = at(t.mean(), day - pd.Timedelta(days=2))
    f["wxf_temp_day_max_d2"] = at(t.max(), day - pd.Timedelta(days=2))
    f["wxf_cdh_d2"] = (f["wxf_temperature_2m_w_d2"] - 24).clip(lower=0)
    f["wxf_hdh_d2"] = (16 - f["wxf_temperature_2m_w_d2"]).clip(lower=0)
    return f


def with_forecast_errors(w, seed):
    rng = np.random.default_rng(seed)
    noisy, days = w.copy(), w.index.normalize()
    for c, kind in KIND.items():
        e = FORECAST_ERROR[kind]
        per_day = pd.Series(rng.normal(0, e["day"], days.nunique()), index=days.unique())
        err = per_day.reindex(days).to_numpy() + rng.normal(0, e["hour"], len(noisy))
        if kind == "radiation":
            noisy[c] = (noisy[c] * (1 + err)).clip(lower=0)
        elif kind == "cloud":
            noisy[c] = (noisy[c] + err).clip(0, 100)
        elif kind == "wind":
            noisy[c] = (noisy[c] + err).clip(lower=0)
        else:
            noisy[c] = noisy[c] + err
    return noisy


WX_FAIR, WX_PERFECT = fair_features(wx), same_day_features(wx)
_noisy_cache = {}


def weather_block(config, seed):
    if config == "no weather":
        return pd.DataFrame(index=idx)
    if config == "fair weather":
        return WX_FAIR
    if config == "perfect weather":
        return WX_PERFECT
    if seed not in _noisy_cache:
        _noisy_cache[seed] = same_day_features(with_forecast_errors(wx, seed))
    return _noisy_cache[seed]


def design(config, seed, use_admie, use_trend):
    X = pd.concat([table[BASE_FEATURES], weather_block(config, seed)], axis=1)
    if use_admie:
        X["admie_fc"], X["admie_load_fc"], X["admie_res_fc"] = table["admie"], table["admie_load"], table["admie_res"]
        X = X.loc[:, X.notna().any()]                            # older tables: no load/RES forecast columns
    if use_trend:
        X["days_since_start"] = table["days_since_start"]
    return X


def fit_predict(mname, X, tr, te):
    Xtr, ytr, Xte = X[tr], y[tr], X[te]
    keep = ~np.isnan(ytr)
    if mname == "Ridge":                                         # Ridge needs complete rows
        keep &= Xtr.notna().all(axis=1).to_numpy()
        Xte = Xte.fillna(Xtr[keep].median())
    model = make_model(mname).fit(Xtr[keep], ytr[keep])
    return model.predict(Xte)


def label(mname, config, use_admie, use_trend):
    return f"{mname} | {config}" + (" + ADMIE" if use_admie else "") + (" + trend" if use_trend else "")


def baselines(tr, te):
    t = table
    bias = (t["admie"][tr] - t["target"][tr]).groupby(idx[tr].hour).mean()
    return {NAIVE: t["lag_7d"][te].to_numpy(),
            ADMIE_PUB: t["admie"][te].to_numpy(),
            ADMIE_COR: (t["admie"][te] - idx[te].hour.map(bias).to_numpy()).to_numpy()}


# ---------------------------------------------------------------- 3. holdout (as in 33)
tr, te = np.asarray(idx < TEST_START), np.asarray(idx >= TEST_START)
print(f"\n=== HOLDOUT  train {idx[tr].min().date()} -> {idx[tr].max().date()} ({tr.sum()} h) | "
      f"test {idx[te].min().date()} -> {idx[te].max().date()} ({te.sum()} h)")
hold_preds = baselines(tr, te)
for config in CONFIGS:
    seeds = SEEDS_HOLDOUT if config.startswith("forecast~") else [None]
    for use_admie in (False, True):
        for mname in ("Ridge", "HGB"):
            p = np.mean([fit_predict(mname, design(config, s, use_admie, False), tr, te) for s in seeds], axis=0)
            hold_preds[label(mname, config, use_admie, False)] = p
hold = pd.DataFrame({k: scores(y[te], p) for k, p in hold_preds.items()}).T.sort_values("MAE (MW)")
hold["skill vs seasonal naive (%)"] = 100 * (1 - hold["MAE (MW)"] / hold.loc[NAIVE, "MAE (MW)"])
hold.round(2).to_csv(RESULTS / "35_holdout.csv")
print(hold.round(1).to_string())

# ---------------------------------------------------------------- 4. walk-forward by month
months = [m for m in pd.date_range(WF_START, idx.max(), freq="MS")
          if (idx < m).sum() >= MIN_TRAIN_DAYS * 24 and ((idx >= m) & (idx < m + pd.offsets.MonthBegin(1))).sum() > 0]
combos = [(c, a, False) for c in CONFIGS for a in (False, True)]
if RUN_TREND:
    combos += [(c, a, True) for c in ("no weather", "fair weather", "perfect weather") for a in (False, True)]
print(f"\n=== WALK-FORWARD over {len(months)} months ({months[0]:%Y-%m} -> {months[-1]:%Y-%m}), "
      f"{len(combos) * 2} models + 3 baselines")
wf_pred = {}
wf_index = []
for m in months:
    tr = np.asarray(idx < m)
    te = np.asarray((idx >= m) & (idx < m + pd.offsets.MonthBegin(1)))
    wf_index.append(idx[te])
    for k, p in baselines(tr, te).items():
        wf_pred.setdefault(k, []).append(p)
    for config, use_admie, use_trend in combos:
        for mname in ("Ridge", "HGB"):
            p = fit_predict(mname, design(config, 0, use_admie, use_trend), tr, te)
            wf_pred.setdefault(label(mname, config, use_admie, use_trend), []).append(p)
    print(f"  {m:%Y-%m}: train {tr.sum():6d} h, test {te.sum():4d} h, "
          f"ADMIE-corrected MAE {scores(y[te], wf_pred[ADMIE_COR][-1])['MAE (MW)']:.0f} MW")
wf_index = pd.DatetimeIndex(np.concatenate(wf_index))
wf_pred = {k: np.concatenate(v) for k, v in wf_pred.items()}
y_wf = table["target"].reindex(wf_index).to_numpy()
sub = np.asarray(wf_index >= TEST_START)                             # Apr-Sep 2023, comparable with the holdout
wf = pd.DataFrame({k: {**{f"{n} all months": v for n, v in scores(y_wf, p).items()},
                       **{f"{n} Apr-Sep 2023": v for n, v in scores(y_wf[sub], p[sub]).items()}}
                   for k, p in wf_pred.items()}).T.sort_values("MAE (MW) all months")
wf.round(2).to_csv(RESULTS / "35_walkforward.csv")
print(wf[["MAE (MW) all months", "RMSE (MW) all months", "MAE (MW) Apr-Sep 2023"]].round(1).to_string())


def best(prefix_filter):
    cand = [k for k in wf.index if prefix_filter(k)]
    return wf.loc[cand, "MAE (MW) all months"].idxmin()


best_fair = best(lambda k: "| fair weather" in k and "ADMIE" not in k)
best_post = best(lambda k: "+ ADMIE" in k and "perfect" not in k and "forecast~" not in k)
per_month = pd.DataFrame({k: pd.Series(np.abs(wf_pred[k] - y_wf), index=wf_index).groupby(wf_index.to_period("M")).mean()
                          for k in [NAIVE, ADMIE_PUB, ADMIE_COR, best_fair, best_post]})
per_month.round(1).to_csv(RESULTS / "35_walkforward_per_month.csv")
print("\n=== walk-forward MAE per month (MW)"); print(per_month.round(0).to_string())

# is the best post-processing model really better than the bias-corrected ADMIE? (block bootstrap by day)
d = pd.Series(np.abs(wf_pred[best_post] - y_wf) - np.abs(wf_pred[ADMIE_COR] - y_wf), index=wf_index)
d = d.groupby(d.index.normalize()).mean().dropna()
rng = np.random.default_rng(0)
boot = [rng.choice(d.to_numpy(), len(d)).mean() for _ in range(5000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"\n{best_post}  minus  {ADMIE_COR}: {d.mean():+.1f} MW per hour "
      f"(95% interval {lo:+.1f} .. {hi:+.1f}; better on {100 * (d < 0).mean():.0f}% of days) -> "
      f"{'clearly BETTER' if hi < 0 else ('clearly WORSE' if lo > 0 else 'no clear difference (interval contains 0)')}")

# ---------------------------------------------------------------- 5. plots
fig, ax = plt.subplots(figsize=(11, 4.5))
xs = np.arange(len(CONFIGS))
for k, (use_admie, color) in enumerate([(False, "C0"), (True, "C2")]):
    vals = [min(wf.loc[label(mn, c, use_admie, False), "MAE (MW) all months"] for mn in ("Ridge", "HGB")) for c in CONFIGS]
    ax.bar(xs + (k - 0.5) * 0.38, vals, width=0.36, color=color,
           label="best of Ridge/HGB" + (" + ADMIE forecast as input" if use_admie else ""))
    for x, v in zip(xs + (k - 0.5) * 0.38, vals):
        ax.annotate(f"{v:.0f}", (x, v), ha="center", va="bottom", fontsize=9)
for name, ls in [(ADMIE_PUB, "--"), (ADMIE_COR, ":")]:
    ax.axhline(wf.loc[name, "MAE (MW) all months"], color="k", ls=ls, lw=1, label=name)
ax.set_xticks(xs, ["no weather", "fair weather", "forecast~ weather", "perfect weather\n(upper bound)"])
ax.set_ylabel("walk-forward MAE (MW)")
ax.set_title(f"Residual load, day-ahead, walk-forward {months[0]:%b %Y} - {months[-1]:%b %Y}")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(PLOTS / "35_mae_by_config.png", dpi=120); plt.show()

fig, ax = plt.subplots(figsize=(12, 4.5))
for k in per_month.columns:
    ax.plot(per_month.index.to_timestamp(), per_month[k], marker="o", label=k)
ax.set_ylabel("MAE (MW)"); ax.set_title("Walk-forward MAE per month"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(PLOTS / "35_walkforward_months.png", dpi=120); plt.show()
print("\nsaved results\\35_holdout.csv, 35_walkforward.csv, 35_walkforward_per_month.csv; "
      "plots\\35_mae_by_config.png, 35_walkforward_months.png")
