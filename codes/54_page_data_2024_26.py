r"""
54_page_data_2024_26.py  -  simulator data for April 2024 - October 2026, joined with 2022-23
---------------------------------------------------------------------------------------------------------
Needs   : results\53_predictions.csv.gz              (53: ADMIE, ADMIE minus its offset, our final model C2)
          results\page_hourly.csv, results\page_daily.csv (47: the 2022-23 simulator data)
          data\admie\prepared\admie_hourly.csv.gz     (31)
          data\weather\prepared\weather_hourly.csv.gz (34, ERA5 = what happened)
          data\weather\prepared\weather_forecast_hourly.csv.gz (48, real forecasts)
Writes  : results\page_hourly_all.csv, results\page_daily_all.csv   (what the page reads)

The same rules as for 2022-23, rebuilt for the new period with our final model (C2 of 53):
  warning light (as 41, cut-offs chosen there: q_low 15%, q_high 33%), from PAST days only:
      calm      = ADMIE's night wind & solar forecast in the lowest 15% of past days
                  OR ADMIE's mean miss over D-8..D-2 in the lowest 15%
      high risk = both in the highest 33%
  90% band (as 42): past 365 days of errors per hour of day, walk-forward by month, widened on
      high-risk days by (past mean |error| on high-risk days) / (all days). Before our model has
      errors of its own (before April 2024) ADMIE-minus-its-offset errors stand in.
  unusual day = 6+ hours outside the band; bad day = ADMIE's worst 10% of the period;
  likely cause = larger night-time anomaly (as 47), or "solar switched off (curtailment)" when the
      midday wind & solar gap is far above its usual level and larger than both night anomalies; facts about the day (as 47), plus the REAL
      weather forecast known the day before (fc_temp_max, fc_wind, fc_wind_level): new for 2024-26.
"""


import numpy as np
import pandas as pd

from paths import PROJECT_DIR, ADMIE_HOURLY, WEATHER_HOURLY
from common import load_script

R = PROJECT_DIR / "results"
HOURLY = ADMIE_HOURLY
WEATHER = WEATHER_HOURLY
FORECAST = PROJECT_DIR / "data" / "weather" / "prepared" / "weather_forecast_hourly.csv.gz"
OURS = "C2 + curtailment + weather"
BIAS = "ADMIE minus its usual offset"
START = "2024-04-01"
Q_LOW, Q_HIGH, MIN_PAST = 0.15, 0.33, 180
LEVEL, WINDOW_DAYS, MIN_ERRORS = 0.90, 365, 200
NIGHT_RISK = [0, 1, 2, 3, 4, 5]

m47 = load_script("47_page_data.py")
read = m47.read


def risk_levels(h):
    idx = h.index
    day = idx.normalize()
    night = np.isin(idx.hour, NIGHT_RISK)
    ae = (h["residual_fc"] - h["residual_actual"]).abs()
    D = pd.DataFrame({"res_level": h.loc[night, "res_fc"].groupby(day[night]).mean(),
                      "admie_mae": ae.groupby(day).mean(), "hours": ae.groupby(day).count()})
    D = D[D["hours"] >= 20]
    D["recent_err"] = D["admie_mae"].shift(2).rolling(7, min_periods=5).mean()
    pq = lambda s, q: s.shift(2).expanding(MIN_PAST).quantile(q)
    calm = (D["res_level"] <= pq(D["res_level"], Q_LOW)) | (D["recent_err"] <= pq(D["recent_err"], Q_LOW))
    high = (D["res_level"] >= pq(D["res_level"], 1 - Q_HIGH)) & (D["recent_err"] >= pq(D["recent_err"], 1 - Q_HIGH))
    return pd.Series(np.where(high, "high risk", np.where(calm, "calm", "normal")), index=D.index)


def band(P, h, level_by_day):
    f, y = P[OURS], P["actual"]
    err_ours = (y - f).dropna()
    err_admie = (h["residual_actual"] - h["residual_fc"]).dropna()
    risk = pd.Series(level_by_day.reindex(P.index.normalize()).fillna("normal").to_numpy(), index=P.index)
    qlo, qhi = (1 - LEVEL) / 2, (1 + LEVEL) / 2
    lo, hi, widen = pd.Series(np.nan, index=P.index), pd.Series(np.nan, index=P.index), []
    for m in pd.date_range(START, P.index.max(), freq="MS"):
        te = (P.index >= m) & (P.index < m + pd.offsets.MonthBegin(1))
        w0 = m - pd.Timedelta(days=WINDOW_DAYS)
        ea = err_admie[(err_admie.index >= w0) & (err_admie.index < pd.Timestamp(START))]
        ea = ea - ea.groupby(ea.index.hour).transform("mean")       # = ADMIE minus its usual offset
        eo = err_ours[(err_ours.index >= max(w0, pd.Timestamp(START))) & (err_ours.index < m)]
        err = pd.concat([ea, eo])
        er = pd.Series(level_by_day.reindex(err.index.normalize()).fillna("normal").to_numpy(), index=err.index)
        k = 1.0
        hm = (er == "high risk").to_numpy()
        if hm.sum() >= MIN_ERRORS:
            k = max(1.0, err[hm].abs().mean() / err.abs().mean())
        widen.append((m, k))
        for hr in range(24):
            for grp in ("high risk", "other"):
                g_te = te & (P.index.hour == hr) & ((risk == "high risk") if grp == "high risk" else (risk != "high risk")).to_numpy()
                g_past = (err.index.hour == hr) & ((er != "high risk").to_numpy() if grp == "other" else True)
                if not g_te.any() or g_past.sum() < 10:
                    continue
                e = err[g_past]
                med = e.median()
                kk = k if grp == "high risk" else 1.0
                lo[g_te] = f[g_te] + med + kk * (e.quantile(qlo) - med)
                hi[g_te] = f[g_te] + med + kk * (e.quantile(qhi) - med)
    out = ((y < lo) | (y > hi)).astype(float)
    out[lo.isna() | y.isna()] = np.nan
    return lo, hi, out, widen


def main():
    P = read(R / "53_predictions.csv.gz")
    P.columns = [c.strip() for c in P.columns]
    P = P[P.index >= pd.Timestamp(START)]
    h = read(HOURLY)
    lv = risk_levels(h)
    lo, hi, outside, widen = band(P, h, lv)

    H = pd.DataFrame(index=P.index)
    H["load_actual"] = h["load_scada"].reindex(P.index)
    H["res_actual"] = h["res_scada"].reindex(P.index)
    H["net_actual"] = P["actual"]
    H["net_admie"] = P["ADMIE published"]
    H["net_admie_bias"] = P[BIAS]
    H["net_ours"] = P[OURS]
    H["band_lo"], H["band_hi"] = lo, hi
    H = H.round(0)
    H["outside"] = outside.map(lambda v: "" if pd.isna(v) else str(int(v)))
    H.insert(0, "date", H.index.strftime("%Y-%m-%d"))
    H.insert(1, "hour", H.index.hour)

    day = P.index.normalize()
    ae = lambda c: (H[c] - H["net_actual"]).abs()
    D = pd.DataFrame({"mae_admie": ae("net_admie").groupby(day).mean(), "mae_bias": ae("net_admie_bias").groupby(day).mean(),
                      "mae_ours": ae("net_ours").groupby(day).mean(),
                      "bias_admie": (H["net_admie"] - H["net_actual"]).groupby(day).mean(),
                      "hours": H["net_actual"].groupby(day).count(),
                      "hours_outside": pd.to_numeric(H["outside"], errors="coerce").groupby(day).sum()}).round(0)
    n = h[np.isin(h.index.hour, m47.NIGHT)]
    g = n.groupby(n.index.normalize())
    res_gap = g.apply(lambda x: (x["res_fc"] - x["res_scada"]).mean())
    load_gap = g.apply(lambda x: (x["load_fc"] - x["load_scada"]).mean())
    norm = lambda s: s.shift(1).rolling(m47.NORM_DAYS, min_periods=10).median()
    res_anom, load_anom = (res_gap - norm(res_gap)).reindex(D.index), (load_gap - norm(load_gap)).reindex(D.index)
    D["night_res_anomaly"], D["night_load_anomaly"] = res_anom.round(0), load_anom.round(0)
    D["bad_day"] = (D["mae_admie"] >= D["mae_admie"].quantile(1 - m47.BAD_SHARE)).astype(int)
    D["cause"] = ""
    bad = D["bad_day"] == 1
    # midday (11-15h): how much more wind & solar ADMIE forecast than the grid received, compared with
    # its usual midday gap (rooftop solar makes that gap large every day, so only the excess counts).
    # Night-time anomalies cannot see curtailment, which happens at midday (added after the first run).
    md = h[(h.index.hour >= 11) & (h.index.hour <= 15)]
    mid_gap = md.groupby(md.index.normalize()).apply(lambda x: (x["res_fc"] - x["res_scada"]).mean())
    mid_anom = (mid_gap - norm(mid_gap)).reindex(D.index)
    D["midday_res_anomaly"] = mid_anom.round(0)
    curt = bad & (mid_anom > 0) & (mid_anom > res_anom.abs()) & (mid_anom > load_anom.abs())
    D.loc[bad, "cause"] = np.where(res_anom[bad].abs() > load_anom[bad].abs(), "wind/solar forecast", "demand forecast")
    D.loc[curt, "cause"] = "solar switched off (curtailment)"
    D["season"] = D.index.month.map(m47.SEASON)
    D["month"] = D.index.strftime("%Y-%m")
    D["dst_day"] = (D["hours"] != 24).astype(int)
    D["risk"] = lv.reindex(D.index).fillna("normal")
    D["hours_outside"] = D["hours_outside"].fillna(0).astype(int)
    D["unusual"] = (D["hours_outside"] >= m47.UNUSUAL_HOURS).astype(int)
    dd = h.index.normalize()
    hol = m47.gr_holidays(range(D.index.min().year, D.index.max().year + 1))
    D["holiday"] = [hol.get(t, "") for t in D.index]
    D["exp_peak_load"] = h["load_fc"].groupby(dd).max().reindex(D.index).round(-1)
    nm = np.isin(h.index.hour, range(0, 6))
    D["exp_res_night"] = h["res_fc"][nm].groupby(dd[nm]).mean().reindex(D.index).round(-1)
    D["exp_wind_level"] = m47.tercile(D["exp_res_night"], ["light", "moderate", "strong"])
    noon = np.isin(h.index.hour, range(11, 15))
    D["exp_res_noon"] = h["res_fc"][noon].groupby(dd[noon]).mean().reindex(D.index).round(-1)
    w = read(WEATHER)
    wd = w.index.normalize()
    day9 = np.isin(w.index.hour, range(9, 18))
    D["temp_min"] = w["temperature_2m_w"].groupby(wd).min().reindex(D.index).round(1)
    D["temp_max"] = w["temperature_2m_w"].groupby(wd).max().reindex(D.index).round(1)
    D["hot_day"] = (D["temp_max"] >= D["temp_max"].quantile(0.95)).astype(int)
    D["cold_day"] = (D["temp_min"] <= D["temp_min"].quantile(0.05)).astype(int)
    D["wind_obs"] = w["wind_speed_100m_windsites"].groupby(wd).mean().reindex(D.index).round(0)
    D["wind_obs_level"] = m47.tercile(D["wind_obs"], ["calm", "moderate", "windy"])
    D["cloud_day"] = w["cloud_cover_w"][day9].groupby(wd[day9]).mean().reindex(D.index).round(0)
    D["sky"] = np.select([D["cloud_day"] < 25, D["cloud_day"] < 60, D["cloud_day"] >= 60],
                         ["sunny", "partly cloudy", "cloudy"], default="")
    fc = read(FORECAST)                                         # known the day before (issued ~48 h ahead)
    fd = fc.index.normalize()
    D["fc_temp_max"] = fc["temperature_2m_w_fc2"].groupby(fd).max().reindex(D.index).round(1)
    D["fc_wind"] = fc["wind_speed_100m_windsites_fc2"].groupby(fd).mean().reindex(D.index).round(0)
    D["fc_wind_level"] = m47.tercile(D["fc_wind"], ["calm", "moderate", "windy"])
    D["model"] = "final (53, C2)"
    D.index.name = "date"
    D = D.reset_index()
    D["date"] = D["date"].dt.strftime("%Y-%m-%d")

    # ---------------- join with 2022-23 (47)
    H1 = pd.read_csv(R / "page_hourly.csv", dtype={"outside": str})
    D1 = pd.read_csv(R / "page_daily.csv")
    D1["model"] = "first (36)"
    Hall = pd.concat([H1, H.reset_index(drop=True)], ignore_index=True)
    Dall = pd.concat([D1, D], ignore_index=True)
    for c in ["hours", "hours_outside", "bad_day", "dst_day", "unusual", "hot_day", "cold_day"]:
        if c in Dall:                                   # keep 0/1 flags as "0"/"1", not "0.0"/"1.0"
            Dall[c] = pd.to_numeric(Dall[c], errors="coerce").round().astype("Int64")
    Hall.to_csv(R / "page_hourly_all.csv", index=False)
    Dall.to_csv(R / "page_daily_all.csv", index=False)

    # ---------------- checks
    print(f"2024-26: {len(H):,} hours, {len(D)} days ({D['date'].min()} -> {D['date'].max()})")
    cov = 1 - pd.to_numeric(H["outside"], errors="coerce").mean()
    print(f"  90% band: {100 * cov:.1f}% of hours inside (target ~90%); "
          f"high-risk widening {min(k for _, k in widen):.2f}-{max(k for _, k in widen):.2f}")
    print("  warning light:", D["risk"].value_counts().to_dict())
    t = D.groupby("risk").agg(days=("bad_day", "size"), bad_share=("bad_day", "mean"),
                              admie=("mae_admie", "mean"), ours=("mae_ours", "mean"))
    print(t.round(2).to_string())
    print(f"  unusual days: {int(D['unusual'].sum())}; bad days: {int(D['bad_day'].sum())}, cause:",
          D.loc[D["bad_day"] == 1, "cause"].value_counts().to_dict())
    ex = D[D["date"] == "2025-05-01"]
    if len(ex):
        print("  example 2025-05-01:", ex[["holiday", "risk", "mae_admie", "mae_ours", "hours_outside",
                                          "fc_temp_max", "fc_wind_level", "cause"]].iloc[0].to_dict())
    print(f"\nSaved {R / 'page_hourly_all.csv'} ({len(Hall):,} hours) and page_daily_all.csv ({len(Dall)} days)")


if __name__ == "__main__":
    main()
