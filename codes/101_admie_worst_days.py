r"""
101_admie_worst_days.py  -  ADMIE's worst days FOR THEIR SEASON, and what was going on that day
-----------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31) and features (33), data\weather\prepared (34, 48),
          data\prices\prepared\prices_hourly.csv.gz
Writes  : results\101_daily.csv, results\101_worst_days.csv, results\101_compare.csv

WHY
  ADMIE's error shifts from year to year (100). Averages hide the mechanism; the worst days may show it.
  "Worst" = worst FOR THE SEASON (option B, 17 Dec): a day much worse than a normal day of the same weeks,
  so a bad winter day or a bad night counts too, not only sunny spring middays.

WHAT IT DOES (description only; changes no model)
  Days from 1 Jan 2024 to 31 Oct 2026 (end of the weather data).
  Daily MAE of ADMIE's net-load error. "Normal" = median daily MAE of the 31 days centred on that day.
  Excess = daily MAE - normal. The 25 days with the largest excess get a profile:
    error     : daily MAE, normal, excess, bias, the 3 worst hours and their error, share of error at midday
    surplus   : ADMIE's largest forecast surplus that day, hours with surplus
    weather   : day-ahead forecast (_fc1) minus actual (ERA5), daily means of wind at the wind farms (m/s),
                solar radiation 09-17h (W/m2), temperature (C)
    calendar  : weekday, weekend, holiday
    market    : lowest day-ahead price, hours with price <= 0 (a sign of curtailment); price data end Oct 2026
    night     : at 0-5h, demand part and renewables part of the error (they separate only in the dark)
  Then the same profile averaged over the 25 worst days vs all other days, to see what is different.

HOW TO READ IT (written before running)
  Look for TYPES of bad day: big weather-forecast miss (wind or sun), curtailment (price <= 0), holidays,
  night (demand or renewables part). If most worst days share a type, that is ADMIE's main kind of mistake.
  If they all look different, the bad days are not one pattern.

Run:  python 101_admie_worst_days.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
WEATHER = PROJECT_DIR / "data" / "weather" / "prepared"
PRICES = PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz"
START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2026-11-01")
N_WORST = 25
m36 = load_script("36_admie_error_model.py")


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    h = m36.read(m36.HOURLY_FILE)
    h = h[(h.index >= START) & (h.index < END)]
    t = m36.read(m36.FEATURES_FILE)[["weekend", "holiday"]]
    era = pd.read_csv(WEATHER / "weather_hourly.csv.gz", parse_dates=["timestamp_local"]).set_index("timestamp_local")
    fc = pd.read_csv(WEATHER / "weather_forecast_hourly.csv.gz", parse_dates=["timestamp_local"]).set_index("timestamp_local")
    pr = pd.read_csv(PRICES)
    pr.index = pd.to_datetime(pr["date"]) + pd.to_timedelta(pr["hour"], unit="h")
    price = pr["price"]

    d = pd.DataFrame({
        "err": h["residual_fc"] - h["residual_actual"],
        "surplus": h["res_fc"] - h["load_fc"],
        "demand_part": h["load_fc"] - h["load_scada"],
        "res_part": h["res_fc"] - h["res_scada"],
    })
    d = d.join(t, how="left")
    d["wind_fc_minus_actual"] = fc["wind_speed_100m_windsites_fc1"].reindex(d.index) - era["wind_speed_100m_windsites"].reindex(d.index)
    d["sun_fc_minus_actual"] = fc["shortwave_radiation_mean_fc1"].reindex(d.index) - era["shortwave_radiation_mean"].reindex(d.index)
    d["temp_fc_minus_actual"] = fc["temperature_2m_w_fc1"].reindex(d.index) - era["temperature_2m_w"].reindex(d.index)
    d["price"] = price.reindex(d.index)
    d = d[d["err"].notna()]
    hr = d.index.hour
    day = d.index.normalize()

    g = d.groupby(day)
    D = pd.DataFrame({
        "MAE": g["err"].apply(lambda v: v.abs().mean()),
        "bias": g["err"].mean(),
        "hours": g["err"].size(),
        "midday_share": d["err"].abs().where((hr >= 9) & (hr <= 17)).groupby(day).sum() / g["err"].apply(lambda v: v.abs().sum()),
        "max_surplus": g["surplus"].max(),
        "surplus_hours": (d["surplus"] > 0).groupby(day).sum(),
        "wind_fc-act": g["wind_fc_minus_actual"].mean(),
        "sun_fc-act_9_17": d["sun_fc_minus_actual"].where((hr >= 9) & (hr <= 17)).groupby(day).mean(),
        "temp_fc-act": g["temp_fc_minus_actual"].mean(),
        "weekend": g["weekend"].max(),
        "holiday": g["holiday"].max(),
        "min_price": g["price"].min(),
        "price<=0_hours": (d["price"] <= 0).groupby(day).sum().where(g["price"].count() > 0),
        "night_demand_part": d["demand_part"].where(hr <= 5).groupby(day).mean(),
        "night_res_part": d["res_part"].where(hr <= 5).groupby(day).mean(),
    })
    D = D[D["hours"] >= 20]
    D["normal"] = D["MAE"].rolling(31, center=True, min_periods=15).median()
    D["excess"] = D["MAE"] - D["normal"]
    D["weekday"] = D.index.day_name().str[:3]
    D.to_csv(RESULTS / "101_daily.csv")

    W = D.sort_values("excess", ascending=False).head(N_WORST).copy()
    worst_hours = []
    for dd in W.index:
        x = d.loc[d.index.normalize() == dd, "err"]
        top = x.abs().sort_values(ascending=False).head(3).index
        worst_hours.append(", ".join(f"{i.hour:02d}h {x[i]:+.0f}" for i in sorted(top)))
    W["worst_3_hours"] = worst_hours
    W.to_csv(RESULTS / "101_worst_days.csv")
    cols1 = ["weekday", "MAE", "normal", "excess", "bias", "midday_share", "worst_3_hours"]
    cols2 = ["max_surplus", "surplus_hours", "wind_fc-act", "sun_fc-act_9_17", "temp_fc-act", "weekend", "holiday",
             "min_price", "price<=0_hours", "night_demand_part", "night_res_part"]
    print(f"Days analysed: {len(D)} ({D.index.min().date()} to {D.index.max().date()})")
    print(f"\n1. The {N_WORST} days most worse than normal for their season (MW unless stated):")
    print("\n   error")
    print(W[cols1].round(2).to_string())
    print("\n   what was going on (wind m/s, sun W/m2, temp C, price EUR/MWh; fc-act = forecast minus actual)")
    print(W[cols2].round(1).to_string())

    rest = D.drop(W.index)
    C = pd.DataFrame({"worst days (mean)": W[cols2[:-0] if False else cols2 + ["bias", "midday_share"]].mean(numeric_only=True),
                      "other days (mean)": rest[cols2 + ["bias", "midday_share"]].mean(numeric_only=True)})
    C.loc["abs wind fc-act"] = [W["wind_fc-act"].abs().mean(), rest["wind_fc-act"].abs().mean()]
    C.loc["abs sun fc-act 9-17"] = [W["sun_fc-act_9_17"].abs().mean(), rest["sun_fc-act_9_17"].abs().mean()]
    C.loc["abs temp fc-act"] = [W["temp_fc-act"].abs().mean(), rest["temp_fc-act"].abs().mean()]
    C.loc["year 2024 / 2025 / 2026 (count)"] = [
        " / ".join(str(int((W.index.year == y).sum())) for y in (2024, 2025, 2026)), ""]
    C.to_csv(RESULTS / "101_compare.csv")
    print(f"\n2. The {N_WORST} worst days vs all other days:")
    print(C.to_string())
    print("\nSaved results\\101_*.csv")


if __name__ == "__main__":
    main()
