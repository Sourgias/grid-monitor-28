r"""
106_weather_surprise.py  -  how much of ADMIE's miss is just the weather doing something unexpected?
------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared\admie_hourly.csv.gz             (31)
          data\weather\prepared\weather_hourly.csv.gz         (34: ERA5 = the weather that happened)
          data\weather\prepared\weather_forecast_hourly.csv.gz (48: real day-ahead weather forecasts, fc2)
          results\70_predictions.csv.gz                       (70: "C2 tuned")
Writes  : results\106_surprise_by_year.csv   how wrong the WEATHER forecast was, by year
          results\106_split_by_year.csv      ADMIE's and C2's miss split into "weather" + "rest"
          results\106_fit.csv                the small regression used for the split

WHY
  ADMIE's net-load forecast (demand - renewables) misses for two kinds of reasons:
    (a) the weather did something the weather forecast did not say  -> nobody could know at noon of D-1
    (b) everything else: ADMIE's own method, curtailment, rooftop solar ...
  Our C2 can only fix (b). And if 2025 was simply a year with bad WEATHER forecasts, that would be the
  boring answer to "why was 2025 so bad?".

WHAT IT DOES
  Weather surprise of an hour = what happened (ERA5) - what was forecast (fc2, ~48 h before), for
    wind speed at 100 m on the wind sites (m/s)   and   solar radiation (W/m2).
  Period: April-October of 2024, 2025 and 2026 (fc2 starts April 2024, ERA5 here ends October 2026),
  so the three years are compared on the SAME months.
  Surplus hours as in 80: ADMIE's forecast renewables - forecast demand > 0; bands as in 80.
  Net miss = forecast - actual (positive = forecast too high), as in 80.

  1. How wrong was the weather forecast, by year and band? (mean |surprise| and mean surprise)
  2. A small linear fit: ADMIE's net miss ~ wind surprise + wind surprise x forecast wind + solar surprise.
     Fitted ONLY on hours with no forecast surplus (little or no curtailment there), all three years
     together. Then used on every hour: "weather part" = what the fit predicts, "rest" = miss - weather part.
     By year and band: bias and MAE of the miss, of the weather part and of the rest, for ADMIE and C2.

HOW TO READ IT (written before running)
  - If the weather surprise is clearly bigger in 2025 (part 1) and the weather part explains most of
    2025's extra miss (part 2)               -> 2025 was a bad WEATHER year. Boring, but an answer.
  - If the surprise is similar every year and the "rest" carries 2025's extra miss
                                             -> the weather is not the reason; look at (b): curtailment.
  - On surplus hours, a NEGATIVE rest (forecast too low) that the weather does not explain is what
    curtailment would look like: less renewables entered the grid than the weather allowed.
  Limits: our weather sites are few and are not ADMIE's weather; the fit is linear and rough. Read the
  split as an ESTIMATE, not as exact MW.

Run:  python 106_weather_surprise.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import read

DATA = PROJECT_DIR / "data"
RESULTS = PROJECT_DIR / "results"
BANDS = [("no surplus", -1e9, 0), ("0-500", 0, 500), ("500-1500", 500, 1500),
         ("1500-3000", 1500, 3000), ("> 3000", 3000, 1e9)]
MONTHS = range(4, 11)            # April-October: the months all three years have
YEARS = [2024, 2025, 2026]


def band_of(s):
    out = pd.Series(index=s.index, dtype=object)
    for name, lo, hi in BANDS:
        out[(s > lo) & (s <= hi)] = name
    return out


def main():
    pd.set_option("display.width", 220)
    h = read(DATA / "admie" / "prepared" / "admie_hourly.csv.gz")
    era = read(DATA / "weather" / "prepared" / "weather_hourly.csv.gz")
    fc = read(DATA / "weather" / "prepared" / "weather_forecast_hourly.csv.gz")
    c2 = read(RESULTS / "70_predictions.csv.gz")

    d = pd.DataFrame({
        "surplus": h["res_fc"] - h["load_fc"],
        "miss_admie": h["residual_fc"] - h["residual_actual"],
        "miss_c2": c2["C2 tuned"].reindex(h.index) - h["residual_actual"],
        "wind_fc": fc["wind_speed_100m_windsites_fc2"].reindex(h.index),
        "d_wind": era["wind_speed_100m_windsites"].reindex(h.index) - fc["wind_speed_100m_windsites_fc2"].reindex(h.index),
        "d_sun": era["shortwave_radiation_mean"].reindex(h.index) - fc["shortwave_radiation_mean_fc2"].reindex(h.index),
    })
    d = d[d.index.year.isin(YEARS) & d.index.month.isin(MONTHS)].dropna()
    d["year"] = d.index.year
    d["band"] = band_of(d["surplus"])
    print(f"Hours used (April-October, with weather, ADMIE and C2): "
          + ", ".join(f"{y}: {int((d.year == y).sum())}" for y in YEARS))

    # check: C2's 'actual' is the same net load as ADMIE's file
    chk = (c2["actual"].reindex(d.index) - (h["residual_actual"].reindex(d.index))).abs().max()
    print(f"check: largest |C2 file 'actual' - residual_actual| = {chk:.3f} MW (should be ~0)\n")

    # ---------------- 1. how wrong was the weather forecast?
    rows = []
    for yr in YEARS:
        for bname, _, _ in BANDS:
            x = d[(d.year == yr) & (d.band == bname)]
            if len(x) == 0:
                continue
            rows.append({"year": yr, "band": bname, "hours": len(x),
                         "wind |surprise| m/s": x.d_wind.abs().mean(), "wind surprise m/s": x.d_wind.mean(),
                         "sun |surprise| W/m2": x.d_sun.abs().mean(), "sun surprise W/m2": x.d_sun.mean()})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "106_surprise_by_year.csv", index=False)
    print("1. How wrong was the WEATHER forecast? (happened - forecast; |..| = average size, no sign)")
    print(S.round(2).to_string(index=False))

    # ---------------- 2. fit on no-surplus hours, split the miss
    def X(z):
        return np.column_stack([np.ones(len(z)), z.d_wind, z.d_wind * z.wind_fc, z.d_sun])

    calm = d[d.band == "no surplus"]
    coef, *_ = np.linalg.lstsq(X(calm), calm.miss_admie.to_numpy(), rcond=None)
    pred_calm = X(calm) @ coef
    r2 = 1 - ((calm.miss_admie - pred_calm) ** 2).sum() / ((calm.miss_admie - calm.miss_admie.mean()) ** 2).sum()
    F = pd.DataFrame({"term": ["constant", "wind surprise", "wind surprise x forecast wind", "solar surprise"],
                      "MW per unit": coef})
    F.to_csv(RESULTS / "106_fit.csv", index=False)
    print(f"\n2a. Fit on {len(calm)} no-surplus hours: ADMIE's miss ~ weather surprise. R2 = {r2:.2f} "
          f"(share of the miss's ups and downs that the weather surprise explains)")
    print(F.round(2).to_string(index=False))

    w = X(d) @ coef - coef[0]          # weather part only (the constant is ADMIE's usual offset, not weather)
    d["weather"] = w
    rows = []
    for yr in YEARS:
        for bname, _, _ in BANDS:
            x = d[(d.year == yr) & (d.band == bname)]
            if len(x) == 0:
                continue
            rows.append({"year": yr, "band": bname, "hours": len(x),
                         "ADMIE MAE": x.miss_admie.abs().mean(), "ADMIE bias": x.miss_admie.mean(),
                         "weather part": x.weather.mean(), "ADMIE rest": (x.miss_admie - x.weather).mean(),
                         "ADMIE rest MAE": (x.miss_admie - x.weather).abs().mean(),
                         "C2 MAE": x.miss_c2.abs().mean(), "C2 bias": x.miss_c2.mean(),
                         "C2 rest": (x.miss_c2 - x.weather).mean()})
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "106_split_by_year.csv", index=False)
    print("\n2b. The miss split into 'weather part' + 'rest', by year and band (MW; forecast - actual; "
          "bias and parts are averages WITH sign, MAE without):")
    print(T.round(0).to_string(index=False))
    print("\nSaved results\\106_*.csv")


if __name__ == "__main__":
    main()
