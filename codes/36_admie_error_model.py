r"""
36_admie_error_model.py  -  learn the ERROR of the ADMIE day-ahead forecast (residual learning)
-----------------------
Needs:    data\admie\prepared\admie_features.csv.gz   (33_admie_features.py)
          data\admie\prepared\admie_hourly.csv.gz     (31_admie_build.py)
          data\weather\prepared\weather_hourly.csv.gz (34_weather_download.py)
Produces: results\36_scores.csv              MAE / RMSE / WAPE per model, whole walk-forward
          results\36_per_month.csv           MAE per model per month
          results\36_choose_confirm.csv      model chosen on 2022, checked on 2023
          results\36_predictions.csv.gz      hourly predictions of every model
          plots\36_mae_per_month.png

Idea (from 35): no fair model WITHOUT the ADMIE forecast comes close to it (~712 vs ~268 MW).
So instead of predicting the residual load from scratch, we predict what ADMIE will get WRONG:
        target_model = actual - ADMIE      prediction = ADMIE + model
The model sees calendar, extra holidays, the ADMIE forecasts themselves, recent ADMIE errors
(D-2, D-3, D-7, means of 2-8 and 2-29 days, morning of D-1, daily mean of D-2) and
"fair" weather (observed at D-2, same hour). Ensemble = mean of Ridge and HGB(absolute_error).

Forecast moment: 12:00 of D-1, for the 24 hours of D (as 33/35).
  - ADMIE errors of D-2 and older: fully observed by then.
  - err_morning_d1 (00-11h of D-1): NOT available at 12:00 -> OFF by default.
    Checked with the ADMIE API field 'file_published': the SCADA load and RES
    files of day D are published on D+1 at 06:05, so the D-1 morning is public only the
    next day (leak). The D-2 file is out at 06:05 of D-1 (fine). The ISP1 forecast _01 of
    day D is published on D-1 at 09:20 (fine); _02 comes at 13:20 (not used).
    USE_MORNING_D1 = True only to show what the leak would add (231.7 vs 236.0 MW).

Evaluation
  - Walk-forward by month, Jul 2022 - Sep 2023 (15 folds), training on everything before.
  - Honest choice: candidates are compared on Jul-Dec 2022 only (CHOOSE period); the chosen
    one is then judged on Jan-Sep 2023 (CONFIRM period) against the bias-corrected ADMIE.
    A model more complex than PREFERRED is chosen only if it is better by > CHOOSE_TOL_MW.
  - Day-block bootstrap of the MAE difference -> "clearly BETTER / WORSE / no clear difference".
  - "perfect weather" uses the real weather of D (ERA5): an UPPER BOUND, not a fair forecast.
"""

import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paths import PROJECT_DIR, ADMIE_FEATURES, ADMIE_HOURLY, WEATHER_HOURLY
from common import in_period, on_days, read

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ settings
DATA = PROJECT_DIR / "data"
FEATURES_FILE = ADMIE_FEATURES
HOURLY_FILE = ADMIE_HOURLY
WEATHER_FILE = WEATHER_HOURLY
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"

WF_START, WF_END = "2022-07-01", "2023-09-01"     # first and last test month
CHOOSE = ("2022-07-01", "2022-12-31")             # pick the model here
CONFIRM = ("2023-01-01", "2023-09-30")            # ... and judge it here
PREFERRED = "ENS     | cal+ADMIE"         # the simple default model (no weather)
CHOOSE_TOL_MW = 2.0                       # another model must beat it by more than this on CHOOSE
USE_MORNING_D1 = False      # True = leak (see docstring), for comparison only
RUN_PERFECT = True                                # upper bound with real weather of D
N_BOOT = 2000
SEED = 42
SHOW_PLOTS = True

CAL = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "dow_sin", "dow_cos", "weekend",
       "holiday", "day_after_holiday", "day_before_holiday", "august_break", "summer_time",
       "sun_elevation", "sun_up"]
EASTER = ["2021-05-02", "2022-04-24", "2023-04-16", "2024-05-05", "2025-04-20", "2026-04-12"]   # 2024-26 added 2026-11-28
WX_VARS = ["temperature_2m_w", "shortwave_radiation_mean", "wind_speed_100m_windsites", "cloud_cover_w"]



def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=10))


def hgb_ae():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.03,
                                         max_leaf_nodes=15, min_samples_leaf=100,
                                         l2_regularization=1.0, random_state=0)


# ------------------------------------------------------------------ data

def build_features():
    t = read(FEATURES_FILE)
    h = read(HOURLY_FILE)
    wx = read(WEATHER_FILE)
    idx = t.index
    day = idx.normalize()

    def at(s, when):                       # value of series s at the timestamps `when`
        return s.reindex(when).to_numpy()

    err = h["residual_fc"] - h["residual_actual"]          # ADMIE error (forecast - actual)

    F = t[CAL].copy()                                      # calendar (from 33)

    # extra holidays / special periods
    easter = pd.to_datetime(EASTER)
    hol = set(idx[t["holiday"] == 1].normalize().unique())
    bridge = [d - pd.Timedelta(days=1) for d in hol if d.dayofweek == 1] + \
             [d + pd.Timedelta(days=1) for d in hol if d.dayofweek == 3]   # Mon / Fri bridges
    md = idx.strftime("%m-%d")
    F["holy_week"] = on_days(day, [e - pd.Timedelta(days=k) for e in easter for k in range(1, 7)]).astype(int)
    F["easter_week"] = on_days(day, [e + pd.Timedelta(days=k) for e in easter for k in range(0, 7)]).astype(int)
    F["xmas_period"] = ((md >= "12-24") | (md <= "01-06")).astype(int)
    F["bridge_day"] = on_days(day, bridge).astype(int)

    # ADMIE forecasts + recent ADMIE errors
    A = pd.DataFrame(index=idx)
    A["admie"] = t["admie"]
    A["admie_load"] = t["admie_load"]
    A["admie_res"] = t["admie_res"]
    for k in (2, 3, 7):
        A[f"err_d{k}"] = at(err, idx - pd.Timedelta(days=k))
    A["err_mean_2_8"] = np.nanmean(np.column_stack(
        [at(err, idx - pd.Timedelta(days=k)) for k in range(2, 9)]), axis=1)
    A["err_mean_2_29"] = np.nanmean(np.column_stack(
        [at(err, idx - pd.Timedelta(days=k)) for k in range(2, 30)]), axis=1)
    if USE_MORNING_D1:
        em = err[err.index.hour < 12]
        A["err_morning_d1"] = at(em.groupby(em.index.normalize()).mean(), day - pd.Timedelta(days=1))
    ed = err.groupby(err.index.normalize()).mean()
    A["err_daymean_d2"] = at(ed, day - pd.Timedelta(days=2))

    # fair weather: observed 2 days earlier, same hour
    W = pd.DataFrame({f"{c}_d2": at(wx[c], idx - pd.Timedelta(days=2)) for c in WX_VARS}, index=idx)
    # perfect weather: the real weather of D (upper bound only)
    P = pd.DataFrame({c: at(wx[c], idx) for c in WX_VARS + ["direct_radiation_mean"]}, index=idx)
    return t["target"], t["admie"], F, A, W, P


# ------------------------------------------------------------------ walk-forward
def months():
    return pd.date_range(WF_START, WF_END, freq="MS")


def wf_model(X, y, adm, make, fill_median):
    idx = X.index
    target = y - adm
    out = []
    for m in months():
        tr = (idx < m) & y.notna().to_numpy() & adm.notna().to_numpy()
        te = (idx >= m) & (idx < m + pd.offsets.MonthBegin(1))
        Xtr, Xte = X[tr], X[te]
        if fill_median:                                    # Ridge cannot take NaN
            med = Xtr.median()
            Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
        mdl = make().fit(Xtr, target[tr])
        out.append(pd.Series(mdl.predict(Xte) + adm[te].to_numpy(), idx[te]))
    return pd.concat(out)


def wf_bias_corrected(y, adm):
    """ADMIE minus its mean error per hour of day, learned on the past only."""
    idx = y.index
    out = []
    for m in months():
        tr = idx < m
        te = (idx >= m) & (idx < m + pd.offsets.MonthBegin(1))
        b = (adm[tr] - y[tr]).groupby(idx[tr].hour).mean()
        out.append(pd.Series(adm[te].to_numpy() - idx[te].hour.map(b).to_numpy(), idx[te]))
    return pd.concat(out)


# ------------------------------------------------------------------ scoring
def scores(P, y):
    rows = {}
    for k in P:
        e = (P[k] - y).dropna()
        rows[k] = {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                   "WAPE_%": 100 * e.abs().sum() / y.loc[e.index].abs().sum(), "hours": len(e)}
    return pd.DataFrame(rows).T


def boot_diff(a, b, y, rng):
    """MAE(a) - MAE(b), 95% day-block bootstrap interval."""
    d = pd.DataFrame({"a": (a - y).abs(), "b": (b - y).abs()}).dropna()
    day = d.groupby(d.index.normalize()).agg(["sum", "count"])
    sa, sb, n = day[("a", "sum")].to_numpy(), day[("b", "sum")].to_numpy(), day[("a", "count")].to_numpy()
    i = rng.integers(0, len(day), size=(N_BOOT, len(day)))
    r = (sa[i].sum(1) - sb[i].sum(1)) / n[i].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    verdict = "clearly BETTER" if hi < 0 else "clearly WORSE" if lo > 0 else "no clear difference"
    return (sa.sum() - sb.sum()) / n.sum(), lo, hi, verdict



# ------------------------------------------------------------------ main
def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    y, adm, F, A, W, P = build_features()
    print(f"Table {y.index.min().date()} -> {y.index.max().date()}, walk-forward {WF_START} -> "
          f"{WF_END[:7]} ({len(months())} folds), err_morning_d1 {'ON' if USE_MORNING_D1 else 'OFF'}")

    wf_idx = y.index[y.index >= pd.Timestamp(WF_START)]
    preds = {"ADMIE published": adm.loc[wf_idx], "ADMIE bias-corrected (hour)": wf_bias_corrected(y, adm)}

    sets = {"cal+ADMIE": [F, A], "cal+ADMIE+fairWX": [F, A, W]}
    if RUN_PERFECT:
        sets["cal+ADMIE+PERFECT WX (upper bound)"] = [F, A, P]
    for name, parts in sets.items():
        X = pd.concat(parts, axis=1)
        t0 = time.time()
        r = wf_model(X, y, adm, ridge, fill_median=True)
        g = wf_model(X, y, adm, hgb_ae, fill_median=False)
        preds[f"Ridge   | {name}"] = r
        preds[f"HGB-AE  | {name}"] = g
        preds[f"ENS     | {name}"] = (r + g) / 2
        print(f"  {name:<38} {time.time() - t0:5.0f} s")

    Pdf = pd.DataFrame(preds)
    yy = y.reindex(Pdf.index)
    Pdf.assign(actual=yy).to_csv(RESULTS_DIR / "36_predictions.csv.gz", compression="gzip")

    pd.set_option("display.width", 200)
    sc = scores(Pdf, yy).sort_values("MAE")
    sc.to_csv(RESULTS_DIR / "36_scores.csv")
    print("\nWhole walk-forward (MW):")
    print(sc.round(1).to_string())

    pm = (Pdf.sub(yy, axis=0).abs().groupby(Pdf.index.to_period("M")).mean())
    pm.to_csv(RESULTS_DIR / "36_per_month.csv")
    base = "ADMIE bias-corrected (hour)"
    wins = (pm.lt(pm[base], axis=0)).sum()
    print(f"\nMonths better than '{base}' (of {len(pm)}):")
    print(wins.drop(base).sort_values(ascending=False).to_string())

    # ---------------- honest choice: choose on 2022, confirm on 2023
    fair = [k for k in Pdf if k.startswith(("Ridge", "HGB", "ENS")) and "PERFECT" not in k]
    mae_choose = {k: (in_period(Pdf[k], CHOOSE) - in_period(yy, CHOOSE)).abs().mean() for k in fair}
    best = min(mae_choose, key=mae_choose.get)
    # a more complex model must beat the simple default by more than CHOOSE_TOL_MW on the
    # choose period, otherwise the simpler one is kept (differences of a few tenths of a MW
    # flip between library versions and are noise)
    if PREFERRED in mae_choose and mae_choose[best] > mae_choose[PREFERRED] - CHOOSE_TOL_MW:
        if best != PREFERRED:
            print(f"  {best.strip()} was {mae_choose[PREFERRED] - mae_choose[best]:.1f} MW better on the "
                  f"choose period (< {CHOOSE_TOL_MW} MW): keeping the simpler {PREFERRED.strip()}")
        best = PREFERRED
    rows = []
    for k in [best, "ADMIE published"]:
        for pname, p in (("CHOOSE", CHOOSE), ("CONFIRM", CONFIRM)):
            a, b, yt = in_period(Pdf[k], p), in_period(Pdf[base], p), in_period(yy, p)
            d, lo, hi, v = boot_diff(a, b, yt, rng)
            rows.append({"model": k, "period": pname, "MAE": (a - yt).abs().mean(),
                         "MAE_bias_corrected": (b - yt).abs().mean(),
                         "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    cc = pd.DataFrame(rows)
    cc.to_csv(RESULTS_DIR / "36_choose_confirm.csv", index=False)
    print(f"\nChosen on {CHOOSE[0]}..{CHOOSE[1]} (simplest within {CHOOSE_TOL_MW} MW of the best fair model): {best}")
    print(cc.round(1).to_string(index=False))

    # ---------------- plot
    show = ["ADMIE published", base, best]
    if RUN_PERFECT:
        show.append("ENS     | cal+ADMIE+PERFECT WX (upper bound)")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for k in show:
        ax.plot(pm.index.to_timestamp(), pm[k], marker="o", lw=1.8 if k == best else 1.2,
                ls=":" if "PERFECT" in k else "-", label=f"{k.strip()} ({sc.loc[k, 'MAE']:.0f})")
    ax.axvspan(pd.Timestamp(CHOOSE[0]), pd.Timestamp(CHOOSE[1]), color="grey", alpha=0.1,
               label="choose period")
    ax.set_ylabel("MAE residual load (MW)")
    ax.set_title("Learning the ADMIE error: monthly walk-forward MAE")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "36_mae_per_month.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print("\nSaved results\\36_*.csv, results\\36_predictions.csv.gz, plots\\36_mae_per_month.png")


if __name__ == "__main__":
    main()
