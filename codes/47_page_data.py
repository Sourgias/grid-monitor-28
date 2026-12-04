r"""
47_page_data.py  -  build the two data files the prototype page reads
---------------
Needs:    results\36_predictions.csv.gz, results\41_risk_rule_daily.csv,
          results\42_band_hourly.csv.gz, data\admie\prepared\admie_hourly.csv.gz
Produces: results\page_hourly.csv   one row per hour: actual demand / RES / net load, ADMIE,
                                    bias-corrected ADMIE, our forecast, 90% band, outside flag
          results\page_daily.csv    one row per day: errors, ADMIE bias, risk level, hours outside
                                    the band, unusual-day flag, worst-10% flag, likely cause,
                                    and facts about the day for the simulator:
            known at 12:00 the day before (shown before "Reveal"):
              holiday            name of the Greek public holiday, if any
              exp_peak_load      ADMIE's forecast of the day's peak demand (MW, total incl. rooftop PV)
              exp_res_night      ADMIE's forecast wind & solar 00-05h (MW) = expected wind (no sun)
              exp_wind_level     light / moderate / strong = tercile of exp_res_night over all days
              exp_res_noon       ADMIE's forecast wind & solar 11-14h (MW)
            what happened (shown only after "Reveal"; ERA5 weather = what really happened):
              temp_min, temp_max population-weighted temperature of the day (C)
              hot_day, cold_day  hottest / coldest 5% of days (by temp_max / temp_min)
              wind_obs           mean wind speed at 100 m over the wind-farm sites (km/h)
              wind_obs_level     calm / moderate / windy = tercile of wind_obs over all days
              cloud_day          mean cloud cover 09-17h (%), sky = sunny / partly cloudy / cloudy

"Likely cause" on ADMIE's worst 10% of days, compared at night (22-05h, no rooftop solar):
  wind & solar anomaly = (RES forecast - SCADA RES) minus its usual value (median of the 28 days before)
  demand anomaly       = (load forecast - SCADA load) minus its usual value (same)
  the larger of the two (in absolute value) is named. Both gaps carry a steady offset caused
  by what each file counts (scripts 43-45), so each is compared with its OWN usual level.
  (The first version compared the raw RES gap, offset included, and so said "wind" too often.)
"""

import numpy as np
import pandas as pd

from paths import PROJECT_DIR, ADMIE_HOURLY, WEATHER_HOURLY
from common import read

R = PROJECT_DIR / "results"
HOURLY = ADMIE_HOURLY
WEATHER = WEATHER_HOURLY
OURS = "ENS     | cal+ADMIE"
NIGHT = [22, 23, 0, 1, 2, 3, 4, 5]
NORM_DAYS = 28
BAD_SHARE = 0.10
UNUSUAL_HOURS = 6
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def gr_holidays(years):
    """{date: name} of Greek public holidays. Easter-based ones from the Orthodox Easter date."""
    from dateutil.easter import easter, EASTER_ORTHODOX
    out = {}
    for y in years:
        for m, d, name in [(1, 1, "New Year's Day"), (1, 6, "Epiphany"), (3, 25, "Independence Day"),
                           (5, 1, "Labour Day"), (8, 15, "Assumption Day"), (10, 28, "Ochi Day"),
                           (12, 25, "Christmas Day"), (12, 26, "Boxing Day")]:
            out[pd.Timestamp(y, m, d)] = name
        e = pd.Timestamp(easter(y, EASTER_ORTHODOX))
        for k, name in [(-48, "Clean Monday"), (-2, "Good Friday"), (0, "Easter Sunday"),
                        (1, "Easter Monday"), (50, "Whit Monday")]:
            out[e + pd.Timedelta(days=k)] = name
    # Labour Day was moved in 2024 because 1 May fell in Holy Week
    if pd.Timestamp(2024, 5, 1) in out:
        out.pop(pd.Timestamp(2024, 5, 1))
        out[pd.Timestamp(2024, 5, 7)] = "Labour Day (moved)"
    return out


def tercile(s, labels):
    """label each value by the tercile it falls in, over all days of the page"""
    q = s.quantile([1 / 3, 2 / 3]).to_numpy()
    return pd.Series(np.select([s <= q[0], s <= q[1], s > q[1]], labels, default=""), index=s.index)



def main():
    P = read(R / "36_predictions.csv.gz")
    h = read(HOURLY)
    B = read(R / "42_band_hourly.csv.gz")
    L = read(R / "41_risk_rule_daily.csv")["level"]

    # ---------------- hourly
    H = pd.DataFrame(index=P.index)
    H["load_actual"] = h["load_scada"].reindex(P.index)
    H["res_actual"] = h["res_scada"].reindex(P.index)
    H["net_actual"] = P["actual"]
    H["net_admie"] = P["ADMIE published"]
    H["net_admie_bias"] = P["ADMIE bias-corrected (hour)"]
    H["net_ours"] = P[OURS]
    H["band_lo"] = B["band_lo"].reindex(P.index)
    H["band_hi"] = B["band_hi"].reindex(P.index)
    H = H.round(0)
    H["outside"] = B["outside"].reindex(P.index).map(lambda v: "" if pd.isna(v) else str(int(v)))
    H.insert(0, "date", H.index.strftime("%Y-%m-%d"))
    H.insert(1, "hour", H.index.hour)
    H.to_csv(R / "page_hourly.csv", index=False)

    # ---------------- daily
    day = P.index.normalize()
    ae = lambda c: (H[c] - H["net_actual"]).abs()
    D = pd.DataFrame({
        "mae_admie": ae("net_admie").groupby(day).mean(),
        "mae_bias": ae("net_admie_bias").groupby(day).mean(),
        "mae_ours": ae("net_ours").groupby(day).mean(),
        "bias_admie": (H["net_admie"] - H["net_actual"]).groupby(day).mean(),
        "hours": H["net_actual"].groupby(day).count(),
        "hours_outside": pd.to_numeric(H["outside"], errors="coerce").groupby(day).sum(),
    }).round(0)
    # likely cause, night-time anomalies against each gap's own recent level
    n = h[np.isin(h.index.hour, NIGHT)]
    g = n.groupby(n.index.normalize())
    res_gap = g.apply(lambda x: (x["res_fc"] - x["res_scada"]).mean())
    load_gap = g.apply(lambda x: (x["load_fc"] - x["load_scada"]).mean())
    norm = lambda s: s.shift(1).rolling(NORM_DAYS, min_periods=10).median()
    res_anom = (res_gap - norm(res_gap)).reindex(D.index)
    load_anom = (load_gap - norm(load_gap)).reindex(D.index)
    D["night_res_anomaly"] = res_anom.round(0)
    D["night_load_anomaly"] = load_anom.round(0)
    D["bad_day"] = (D["mae_admie"] >= D["mae_admie"].quantile(1 - BAD_SHARE)).astype(int)
    D["cause"] = ""
    bad = D["bad_day"] == 1
    D.loc[bad, "cause"] = np.where(res_anom[bad].abs() > load_anom[bad].abs(),
                                   "wind/solar forecast", "demand forecast")
    D["season"] = D.index.month.map(SEASON)
    D["month"] = D.index.strftime("%Y-%m")
    D["dst_day"] = (D["hours"] != 24).astype(int)
    D["risk"] = L.reindex(D.index).fillna("normal")
    D["hours_outside"] = D["hours_outside"].fillna(0).astype(int)
    D["unusual"] = (D["hours_outside"] >= UNUSUAL_HOURS).astype(int)
    # ---------------- facts about the day
    dd = h.index.normalize()
    hol = gr_holidays(range(D.index.min().year, D.index.max().year + 1))
    D["holiday"] = [hol.get(t, "") for t in D.index]
    D["exp_peak_load"] = h["load_fc"].groupby(dd).max().reindex(D.index).round(-1)
    D["exp_res_night"] = h["res_fc"][np.isin(h.index.hour, range(0, 6))].groupby(
        dd[np.isin(h.index.hour, range(0, 6))]).mean().reindex(D.index).round(-1)
    D["exp_wind_level"] = tercile(D["exp_res_night"], ["light", "moderate", "strong"])
    noon = np.isin(h.index.hour, range(11, 15))
    D["exp_res_noon"] = h["res_fc"][noon].groupby(dd[noon]).mean().reindex(D.index).round(-1)
    if WEATHER.exists():
        w = read(WEATHER)
        wd = w.index.normalize()
        day9 = np.isin(w.index.hour, range(9, 18))
        D["temp_min"] = w["temperature_2m_w"].groupby(wd).min().reindex(D.index).round(1)
        D["temp_max"] = w["temperature_2m_w"].groupby(wd).max().reindex(D.index).round(1)
        D["hot_day"] = (D["temp_max"] >= D["temp_max"].quantile(0.95)).astype(int)
        D["cold_day"] = (D["temp_min"] <= D["temp_min"].quantile(0.05)).astype(int)
        D["wind_obs"] = w["wind_speed_100m_windsites"].groupby(wd).mean().reindex(D.index).round(0)
        D["wind_obs_level"] = tercile(D["wind_obs"], ["calm", "moderate", "windy"])
        D["cloud_day"] = w["cloud_cover_w"][day9].groupby(wd[day9]).mean().reindex(D.index).round(0)
        D["sky"] = np.select([D["cloud_day"] < 25, D["cloud_day"] < 60, D["cloud_day"] >= 60],
                             ["sunny", "partly cloudy", "cloudy"], default="")
    else:
        print(f"! {WEATHER} not found: the weather facts are left out (run 34 first)")
    D.index.name = "date"
    D = D.reset_index()
    D["date"] = D["date"].dt.strftime("%Y-%m-%d")
    D.to_csv(R / "page_daily.csv", index=False)

    b = D[D["bad_day"] == 1]
    print(f"page_hourly.csv: {len(H)} hours, page_daily.csv: {len(D)} days")
    print(f"ADMIE's worst {100 * BAD_SHARE:.0f}% of days: {len(b)}; likely cause:")
    print(b["cause"].value_counts().to_string())
    print("\nfacts about the day (check): holidays", int((D["holiday"] != "").sum()),
          "| expected wind", D["exp_wind_level"].value_counts().to_dict())
    if "temp_max" in D:
        print(f"  temperature {D['temp_min'].min():.0f} to {D['temp_max'].max():.0f} C, hot days {int(D['hot_day'].sum())},"
              f" sky {D['sky'].value_counts().to_dict()}")
        ex = D[D["date"] == "2023-06-08"]
        if len(ex):
            print("  example day 2023-06-08:", ex[["holiday", "exp_wind_level", "exp_res_night", "temp_max",
                                                 "wind_obs", "wind_obs_level", "sky"]].iloc[0].to_dict())


if __name__ == "__main__":
    main()
