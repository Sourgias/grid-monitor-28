r"""
33_admie_features.py
--------------------
Day-ahead forecast of the Greek RESIDUAL load (load - RES), first round:
  1. builds the forecasting table: one row per target hour, features that are KNOWN
     at the moment the forecast is made (noon of the day before)
  2. scores simple baselines and ADMIE's own forecast on the test period
  3. screens many models at once with LazyPredict (if installed), plus two models of our own
     that only need scikit-learn, so the script always gives a result

When is the forecast made?  ISSUE_HOUR = 12 on day D-1, for all 24 hours of day D.
At that moment the measurements are known up to the hour 11:00-12:00 of D-1. So:
  allowed : same hour 2 days ago (D-2), 7 days ago (D-7), calendar, sun
  NOT allowed: anything from D-1. Checked with ADMIE's 'file_published' field: the
  SCADA files of day D-1 are published on day D at 06:05, so at noon of D-1 even the morning
  of D-1 is not public yet. USE_D1_MORNING = False (default) leaves those features out;
  True rebuilds the old table (with the leak) for comparison only.

No weather yet (ADMIE does not publish it): it is the next step, so we can see what it adds.

Reads  : data\admie\prepared\admie_hourly.csv.gz
Writes : data\admie\prepared\admie_features.csv.gz
         results\33_baselines.csv, results\33_models.csv
         plots\33_test_week.png, plots\33_mae_by_hour.png
Requires: pandas, numpy, scikit-learn, matplotlib; optional: lazypredict  (pip install lazypredict)
"""

import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings
from paths import PROJECT_DIR, ADMIE_FEATURES, ADMIE_HOURLY
from common import at
DATA = ADMIE_HOURLY
OUT_TABLE = ADMIE_FEATURES
RESULTS = PROJECT_DIR / "results"
PLOTS = PROJECT_DIR / "plots"

TARGET = "residual_actual"
ISSUE_HOUR = 12                 # forecast made at 12:00 of the day before
USE_D1_MORNING = False   # True = old table with D-1 morning features (a leak), for comparison only
TEST_START = "2023-04-01"       # test: Apr - Sep 2023 (spring + summer); train = everything before
LAT, LON = 38.0, 23.7           # Athens, for the sun position
USE_TREND = False               # "days since start": linear models extrapolate it badly with < 1 year of training
RUN_LAZY = True                 # screen many models with LazyPredict if it is installed
SLOW_MODELS = {"GaussianProcessRegressor", "KernelRidge", "QuantileRegressor", "SVR", "NuSVR",
               "TheilSenRegressor", "RANSACRegressor"}   # skipped: very slow on ~10,000 rows

GR_HOLIDAYS = pd.to_datetime([
    # 2021
    "2021-01-01", "2021-01-06", "2021-03-15", "2021-03-25", "2021-04-30", "2021-05-01", "2021-05-02",
    "2021-05-03", "2021-06-20", "2021-06-21", "2021-08-15", "2021-10-28", "2021-12-25", "2021-12-26",
    # 2022
    "2022-01-01", "2022-01-06", "2022-03-07", "2022-03-25", "2022-04-22", "2022-04-24", "2022-04-25",
    "2022-05-01", "2022-06-12", "2022-06-13",
    "2022-08-15", "2022-10-28", "2022-12-25", "2022-12-26",
    "2023-01-01", "2023-01-06", "2023-02-27", "2023-03-25",
    "2023-04-14", "2023-04-16", "2023-04-17", "2023-05-01", "2023-06-04", "2023-06-05",
    "2023-08-15", "2023-10-28", "2023-12-25", "2023-12-26",
    # 2024-2026.
    # 2024: Labour Day was moved from 1 May (Holy Week) to 7 May.
    "2024-01-01", "2024-01-06", "2024-03-18", "2024-03-25", "2024-05-03", "2024-05-05", "2024-05-06",
    "2024-05-07", "2024-06-23", "2024-06-24", "2024-08-15", "2024-10-28", "2024-12-25", "2024-12-26",
    "2025-01-01", "2025-01-06", "2025-03-03", "2025-03-25", "2025-04-18", "2025-04-20", "2025-04-21",
    "2025-05-01", "2025-06-08", "2025-06-09", "2025-08-15", "2025-10-28", "2025-12-25", "2025-12-26",
    "2026-01-01", "2026-01-06", "2026-02-23", "2026-03-25", "2026-04-10", "2026-04-12", "2026-04-13",
    "2026-05-01", "2026-05-31", "2026-06-01", "2026-08-15", "2026-10-28", "2026-12-25", "2026-12-26",
])
AUGUST_BREAK = ("08-08", "08-22")   # the two weeks around 15 August, when much of Greece is on leave

RESULTS.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- helpers
def sun_elevation(index):
    """Sun height above the horizon (degrees) at the middle of each local hour, for Athens."""
    t = index.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
    t = t + pd.Timedelta(minutes=30)
    doy = t.dayofyear.to_numpy()
    hours = (t.hour + t.minute / 60).to_numpy() + LON / 15
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    ha = np.radians(15 * (hours - 12))
    lat = np.radians(LAT)
    s = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(np.nan_to_num(s), -1, 1)))



def scores(y, yhat):
    ok = ~np.isnan(yhat)
    return {"MAE (MW)": mean_absolute_error(y[ok], yhat[ok]),
            "RMSE (MW)": np.sqrt(mean_squared_error(y[ok], yhat[ok])),
            "MAE % of mean": mean_absolute_error(y[ok], yhat[ok]) / np.mean(np.abs(y[ok])) * 100,
            "hours scored": int(ok.sum())}


# ---------------------------------------------------------------- 1. load
df = pd.read_csv(DATA, index_col=0, parse_dates=True).sort_index()
df = df[~df.index.duplicated()]
y_all = df[TARGET]
print(f"{len(df)} hours, {df.index.min()} -> {df.index.max()}")

# ---------------------------------------------------------------- 2. features (known at noon of D-1)
idx = df.index
day = idx.normalize()
X = pd.DataFrame(index=idx)

# calendar
h = idx.hour
X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
doy = idx.dayofyear
X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
dow = idx.dayofweek
X["dow_sin"], X["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
X["weekend"] = (dow >= 5).astype(int)
X["holiday"] = day.isin(GR_HOLIDAYS).astype(int)
X["day_after_holiday"] = (day - pd.Timedelta(days=1)).isin(GR_HOLIDAYS).astype(int)
X["day_before_holiday"] = (day + pd.Timedelta(days=1)).isin(GR_HOLIDAYS).astype(int)
md = idx.strftime("%m-%d")
X["august_break"] = ((md >= AUGUST_BREAK[0]) & (md <= AUGUST_BREAK[1])).astype(int)
X["summer_time"] = idx.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="shift_forward") \
                      .map(lambda t: int(bool(t.dst())) if t is not pd.NaT else 0).to_numpy()

# sun (known in advance, no data needed)
X["sun_elevation"] = sun_elevation(idx)
X["sun_up"] = (X["sun_elevation"] > 0).astype(int)

# lags that exist at noon of D-1
X["lag_2d"] = at(y_all, idx - pd.Timedelta(days=2))              # same hour, D-2
X["lag_7d"] = at(y_all, idx - pd.Timedelta(days=7))              # same hour, D-7
X["mean_same_hour_2_8d"] = np.nanmean(np.column_stack(
    [at(y_all, idx - pd.Timedelta(days=k)) for k in range(2, 9)]), axis=1)
morning = y_all[y_all.index.hour < ISSUE_HOUR]
morning_mean = morning.groupby(morning.index.normalize()).mean()
X["morning_mean_d8"] = at(morning_mean, day - pd.Timedelta(days=8))
if USE_D1_MORNING:                         # LEAK: D-1 is not public at noon of D-1 (see top)
    last_known = day - pd.Timedelta(days=1) + pd.Timedelta(hours=ISSUE_HOUR - 1)   # D-1, 11:00
    X["last_known"] = at(y_all, last_known)
    X["morning_mean_d1"] = at(morning_mean, day - pd.Timedelta(days=1))
    X["morning_change"] = X["morning_mean_d1"] - X["morning_mean_d8"]      # level shift vs a week ago
else:                                      # fair version: latest public morning is D-2
    X["morning_mean_d2"] = at(morning_mean, day - pd.Timedelta(days=2))
    X["morning_change"] = X["morning_mean_d2"] - X["morning_mean_d8"]
daily_mean = y_all.groupby(y_all.index.normalize()).mean()
X["daily_mean_d2"] = at(daily_mean, day - pd.Timedelta(days=2))

# daily min / max / std, like the min/max/std of the 15-min ELF features, but per DAY (ADMIE data are hourly)
#. All of them are known at noon of D-1.
g2 = y_all.groupby(y_all.index.normalize())
for stat in ("min", "max", "std"):
    X[f"daily_{stat}_d2"] = at(getattr(g2, stat)(), day - pd.Timedelta(days=2))          # whole day D-2
gm = morning.groupby(morning.index.normalize())
if USE_D1_MORNING:
    for stat in ("min", "max", "std"):
        X[f"morning_{stat}_d1"] = at(getattr(gm, stat)(), day - pd.Timedelta(days=1))    # 00:00-11:00 of D-1
midday = y_all[(y_all.index.hour >= 11) & (y_all.index.hour <= 15)]                     # rooftop-PV hours
X["midday_min_d2"] = at(midday.groupby(midday.index.normalize()).min(), day - pd.Timedelta(days=2))
# the two parts of the residual load (residual = load - RES), latest public day
for col in ("load_scada", "res_scada"):
    s = df[col][df.index.hour < ISSUE_HOUR]
    lag = 1 if USE_D1_MORNING else 2
    X[f"{col}_morning_mean_d{lag}"] = at(s.groupby(s.index.normalize()).mean(), day - pd.Timedelta(days=lag))

# slow trend (more rooftop PV every month); off by default, see USE_TREND
if USE_TREND:
    X["days_since_start"] = (day - day.min()).days

FEATURES = list(X.columns)
# extra columns, NOT used as features here: trend (35 tests it) and ADMIE's two forecasts (for "+ ADMIE")
table = X.assign(target=y_all, admie=df["residual_fc"], admie_load=df["load_fc"], admie_res=df["res_fc"],
                 days_since_start=(day - day.min()).days)
table = table.dropna(subset=["target"] + FEATURES)
table.round(3).to_csv(OUT_TABLE)
print(f"forecasting table: {len(table)} rows, {len(FEATURES)} features -> {OUT_TABLE.name}")

# ---------------------------------------------------------------- 3. split in time
train = table[table.index < TEST_START]
test = table[table.index >= TEST_START]
print(f"train {train.index.min().date()} -> {train.index.max().date()} ({len(train)} h) | "
      f"test {test.index.min().date()} -> {test.index.max().date()} ({len(test)} h)")
y_tr, y_te = train["target"].to_numpy(), test["target"].to_numpy()

# ---------------------------------------------------------------- 4. baselines and ADMIE
bias_by_hour = (train["admie"] - train["target"]).groupby(train.index.hour).mean()   # train only
admie_corrected = test["admie"] - test.index.hour.map(bias_by_hour).to_numpy()
preds = {
    "seasonal naive (same hour, 7 days ago)": test["lag_7d"].to_numpy(),
    "naive (same hour, 2 days ago)": test["lag_2d"].to_numpy(),
    "mean of same hour, days 2-8": test["mean_same_hour_2_8d"].to_numpy(),
    "ADMIE day-ahead (as published)": test["admie"].to_numpy(),
    "ADMIE day-ahead (bias-corrected on train)": admie_corrected.to_numpy(),
}
base = pd.DataFrame({k: scores(y_te, v) for k, v in preds.items()}).T
print("\n=== baselines on the test period")
print(base.round(1).to_string())
base.round(2).to_csv(RESULTS / "33_baselines.csv")

# ---------------------------------------------------------------- 5. our two models (always run)
ours = {}
for name, model in [("Ridge (linear)", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                    ("HistGradientBoosting", HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                                                           random_state=42))]:
    t0 = time.time()
    model.fit(train[FEATURES], y_tr)
    p = model.predict(test[FEATURES])
    preds[name] = p
    ours[name] = {**scores(y_te, p), "seconds": round(time.time() - t0, 1)}
ours = pd.DataFrame(ours).T
print("\n=== our models (scikit-learn only)")
print(ours.round(1).to_string())

# ---------------------------------------------------------------- 6. LazyPredict screening
lazy = None
if RUN_LAZY:
    try:
        from lazypredict.Supervised import LazyRegressor
        try:
            from lazypredict.Supervised import REGRESSORS
            chosen = [r[1] for r in REGRESSORS if r[0] not in SLOW_MODELS]   # model classes
        except ImportError:
            chosen = "all"

        def mae(y_true, y_pred):
            return mean_absolute_error(y_true, y_pred)

        print(f"\nLazyPredict: fitting {len(chosen) if chosen != 'all' else 'all'} models "
              f"(skipped as slow: {', '.join(sorted(SLOW_MODELS))}) ...")
        try:
            reg = LazyRegressor(verbose=0, ignore_warnings=True, custom_metric=mae, regressors=chosen)
            lazy, _ = reg.fit(train[FEATURES], test[FEATURES], y_tr, y_te)
        except Exception as e:                 # other lazypredict versions take the list differently
            print(f"  model list not accepted ({type(e).__name__}); running ALL models, the slow ones may take minutes")
            reg = LazyRegressor(verbose=0, ignore_warnings=True, custom_metric=mae)
            lazy, _ = reg.fit(train[FEATURES], test[FEATURES], y_tr, y_te)
        lazy = lazy.rename(columns={"mae": "MAE (MW)"}).sort_values("MAE (MW)")
        print("\n=== LazyPredict, sorted by MAE (top 15)")
        print(lazy.head(15).round(3).to_string())
    except ImportError:
        print("\nLazyPredict is not installed: run  pip install lazypredict  and run again "
              "(the baselines and our two models above do not need it).")
    except Exception as e:
        print(f"\nLazyPredict failed ({type(e).__name__}: {str(e)[:150]}). "
              "Our two models above are still valid.")

# ---------------------------------------------------------------- 7. one leaderboard
rows = base[["MAE (MW)", "RMSE (MW)", "MAE % of mean"]].assign(group="baseline / ADMIE")
rows = pd.concat([rows, ours[["MAE (MW)", "RMSE (MW)", "MAE % of mean"]].assign(group="our model")])
if lazy is not None:
    lz = lazy[["MAE (MW)"]].copy()
    lz["RMSE (MW)"] = lazy["RMSE"] if "RMSE" in lazy else np.nan
    lz["MAE % of mean"] = lz["MAE (MW)"] / np.mean(np.abs(y_te)) * 100
    lz.index = "lazy: " + lz.index
    rows = pd.concat([rows, lz.assign(group="LazyPredict")])
rows = rows.sort_values("MAE (MW)")
rows.round(2).to_csv(RESULTS / "33_models.csv")
ref = base.loc["seasonal naive (same hour, 7 days ago)", "MAE (MW)"]
print("\n=== leaderboard (top 12), skill = MAE improvement over the seasonal naive")
show = rows.head(12).copy()
show["skill vs seasonal naive"] = (1 - show["MAE (MW)"] / ref).map("{:+.0%}".format)
print(show.round(1).to_string())

# ---------------------------------------------------------------- 8. plots
best_ours = ours["MAE (MW)"].astype(float).idxmin()
w0 = test.index[0].normalize() + pd.Timedelta(days=14)
sl = (test.index >= w0) & (test.index < w0 + pd.Timedelta(days=7))
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(test.index[sl], y_te[sl], color="k", lw=1.5, label="actual")
ax.plot(test.index[sl], preds[best_ours][sl], lw=1.3, label=best_ours)
ax.plot(test.index[sl], preds["ADMIE day-ahead (bias-corrected on train)"][sl], lw=1.1, label="ADMIE (bias-corrected)")
ax.plot(test.index[sl], preds["seasonal naive (same hour, 7 days ago)"][sl], lw=1, alpha=0.6, label="seasonal naive")
ax.set_ylabel("MW"); ax.set_title("Residual load, day-ahead, one test week"); ax.legend()
fig.tight_layout(); fig.savefig(PLOTS / "33_test_week.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 4))
for name in ["seasonal naive (same hour, 7 days ago)", "ADMIE day-ahead (bias-corrected on train)", best_ours]:
    err = pd.Series(np.abs(preds[name] - y_te), index=test.index)
    err.groupby(err.index.hour).mean().plot(ax=ax, marker=".", label=name)
ax.set_xlabel("hour"); ax.set_ylabel("MAE (MW)"); ax.set_title("Error by hour of day, test period"); ax.legend()
fig.tight_layout(); fig.savefig(PLOTS / "33_mae_by_hour.png", dpi=120); plt.close(fig)

print("\nsaved results\\33_baselines.csv, results\\33_models.csv, plots\\33_test_week.png, plots\\33_mae_by_hour.png")
