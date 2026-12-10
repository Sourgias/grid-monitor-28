r"""
34_weather_download.py  -  hourly weather for Greece, aligned with the ADMIE table
-------------------------------------------------------------------------------------------
Reads   : nothing (downloads from the free Open-Meteo Historical Weather API, no key needed)
Writes  : data\weather\raw\<site>.json                     one raw answer per site (kept as downloaded)
          data\weather\prepared\weather_hourly.csv.gz      one row per LOCAL hour, same clock as
                                                           data\admie\prepared\admie_hourly.csv.gz
          plots\34_weather_check.png
Run     : once, with internet.  Re-running reuses the raw files (OVERWRITE = False).

WHAT and WHY
  ADMIE forecasts the residual load (load - RES) with weather forecasts; our models had no weather.
  The residual load depends on
    - temperature   -> air-conditioning / heating demand  (population-weighted over big cities)
    - solar radiation -> transmission PV AND the hidden rooftop PV that lowers the SCADA load
    - wind at 100 m -> wind farms (most of the transmission RES)

IMPORTANT for the report (honest use of the data):
  These are ACTUAL past weather values (ERA5 reanalysis), not the forecasts that were available the
  day before.  Free archives of real day-ahead weather forecasts start only in January 2024
  (Open-Meteo "Previous Runs API"), after our period.  So a model that uses them for the SAME day is
  an OPTIMISTIC upper bound ("perfect weather forecast").  Fair options, decided in script 35:
    a) use only weather that is already observed at forecast time (e.g. yesterday),
    b) report the same-day version as an upper bound, and/or add realistic forecast noise.

Clock: the API is asked in GMT/UTC; we convert to Europe/Athens exactly like 31_admie_build.py
(local hour start, naive clock; the repeated October hour is averaged into one row).
"""

import argparse
import json
import time
import urllib.parse
import urllib.request

import pandas as pd
import matplotlib.pyplot as plt

from paths import PROJECT_DIR, ADMIE_HOURLY
from common import DEMAND_SITES, WIND_SITES

# ---------------------------------------------------------------- settings
OVERWRITE = False                       # True = download again even if the raw file exists
START, END = "2020-12-20", "2026-10-31" # from 2021 (as the ADMIE data) + a few days before, for lags.
MODEL = "era5"                          # ERA5 (0.25 deg) has wind at 100 m; ERA5-Land does not
TZ = "Europe/Athens"
URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = ["temperature_2m", "relative_humidity_2m", "apparent_temperature", "cloud_cover",
             "shortwave_radiation", "direct_radiation", "diffuse_radiation",
             "wind_speed_10m", "wind_speed_100m"]

# demand sites (mainland; the ADMIE load is "without Crete"), weight = approx. metro population (millions)
# extra sites in windy areas with many wind farms (simple mean of their wind speed)

RAW_DIR = PROJECT_DIR / "data" / "weather" / "raw"
OUT_DIR = PROJECT_DIR / "data" / "weather" / "prepared"
PLOTS_DIR = PROJECT_DIR / "plots"
ADMIE_FILE = ADMIE_HOURLY


# ---------------------------------------------------------------- 1. download (one request per site)
def download(name, lat, lon):
    path = RAW_DIR / f"{name}.json"
    if path.exists() and not OVERWRITE:
        old = json.loads(path.read_text(encoding="utf-8"))
        t = old.get("hourly", {}).get("time", [])
        if t and t[0][:10] <= START and t[-1][:10] >= END:          # covers the whole period -> reuse
            print(f"  {name:<13} raw file exists, reused")
            return old
        print(f"  {name:<13} raw file covers {t[0][:10] if t else '?'} -> {t[-1][:10] if t else '?'}, "
              f"not {START} -> {END}: downloading again")
    query = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
        "hourly": ",".join(VARIABLES), "models": MODEL, "timezone": "GMT",
    })
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(f"{URL}?{query}", timeout=300) as r:   # 6 years per site: give the free API time
                data = json.loads(r.read().decode("utf-8"))
            break
        except Exception as e:                       # network hiccup / rate limit -> wait and retry
            print(f"  {name}: attempt {attempt} failed ({e}); waiting 20 s")
            time.sleep(20)
    else:
        raise RuntimeError(f"Could not download {name}")
    if "hourly" not in data:
        raise RuntimeError(f"Unexpected answer for {name}: {str(data)[:300]}")
    path.write_text(json.dumps(data), encoding="utf-8")
    print(f"  {name:<13} downloaded: {len(data['hourly']['time']):,} hours (grid point "
          f"{data.get('latitude')}, {data.get('longitude')})")
    time.sleep(2)                                    # be polite to the free API
    return data


def to_frame(data):
    h = data["hourly"]
    df = pd.DataFrame({v: h[v] for v in VARIABLES if v in h},
                      index=pd.to_datetime(h["time"]).tz_localize("UTC"))
    df = df.astype(float)
    # Open-Meteo radiation = mean of the PRECEDING hour (value at 13:00 covers 12:00-13:00), while the
    # ADMIE row 12:00 covers 12:00-13:00 -> move radiation one hour back. Temperature etc. are
    # instantaneous values and stay as they are. The clock check at the end verifies this (best at 0).
    rad = [c for c in df.columns if "radiation" in c]
    df[rad] = df[rad].shift(-1)
    return df


def to_local_clock(df):
    # UTC -> Europe/Athens, naive local hour start; the repeated October hour becomes one averaged row
    local = df.copy()
    local.index = local.index.tz_convert(TZ).tz_localize(None)
    return local.groupby(level=0).mean()


# ---------------------------------------------------------------- 2. main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download the actual weather (ERA5) for the demand and wind sites.")
    ap.add_argument("--end", default=END, help=f"last day (default {END}); the archive is a few days behind today")
    END = ap.parse_args().end
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading demand sites")
    demand = {n: to_local_clock(to_frame(download(n, la, lo))) for n, (la, lo, _) in DEMAND_SITES.items()}
    print("Downloading wind sites")
    wind = {n: to_local_clock(to_frame(download(n, la, lo))) for n, (la, lo) in WIND_SITES.items()}

    # ---- one table: weighted national values + a few per-city columns
    w = pd.Series({n: v[2] for n, v in DEMAND_SITES.items()})
    w = w / w.sum()
    out = pd.DataFrame(index=demand["athens"].index)
    for v in ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "cloud_cover"]:
        out[f"{v}_w"] = sum(demand[n][v] * w[n] for n in demand)           # population-weighted
    for v in ["shortwave_radiation", "direct_radiation", "diffuse_radiation"]:
        out[f"{v}_mean"] = pd.concat([demand[n][v] for n in demand], axis=1).mean(axis=1)
    out["wind_speed_100m_windsites"] = pd.concat([wind[n]["wind_speed_100m"] for n in wind], axis=1).mean(axis=1)
    out["wind_speed_10m_w"] = sum(demand[n]["wind_speed_10m"] * w[n] for n in demand)
    out["temp_athens"] = demand["athens"]["temperature_2m"]
    out["temp_thessaloniki"] = demand["thessaloniki"]["temperature_2m"]
    # degree hours: heating below 16 C, cooling above 24 C (common simple thresholds)
    out["hdh"] = (16 - out["temperature_2m_w"]).clip(lower=0)
    out["cdh"] = (out["temperature_2m_w"] - 24).clip(lower=0)
    out.index.name = "timestamp_local"

    # ---- checks
    print("\n=== checks")
    steps = out.index.to_series().diff().value_counts()
    print("hour steps:", {str(k): int(v) for k, v in steps.items()})          # expect 1 h (+ one 2 h in March)
    print("missing values per column:", int(out.isna().sum().sum()))
    print(out.describe().T[["min", "mean", "max"]].round(1).to_string())
    night = out.between_time("00:00", "03:00")["shortwave_radiation_mean"].mean()
    noon = out.between_time("12:00", "14:00")["shortwave_radiation_mean"].mean()
    print(f"radiation at night {night:.1f} W/m2 (should be ~0), at noon {noon:.0f} W/m2 (should be large)")

    if ADMIE_FILE.exists():                                                # does it line up with ADMIE?
        adm = pd.read_csv(ADMIE_FILE, parse_dates=["timestamp_local"]).set_index("timestamp_local")
        j = adm.join(out, how="left")
        print(f"\nADMIE hours with weather: {j['temperature_2m_w'].notna().mean():.2%}")
        r_pv = j["embedded_pv_est"].corr(j["shortwave_radiation_mean"])
        r_wind = j["res_scada"].corr(j["wind_speed_100m_windsites"])
        print(f"corr(rooftop PV estimate, radiation) = {r_pv:.2f}   (expect strongly positive)")
        print(f"corr(transmission RES, wind 100 m)    = {r_wind:.2f}   (expect positive)")
        for k in (-1, 0, 1):                                               # clock check: best at 0
            print(f"  radiation shifted {k:+d} h: corr with rooftop PV {j['embedded_pv_est'].corr(j['shortwave_radiation_mean'].shift(k)):.3f}")

    path = OUT_DIR / "weather_hourly.csv.gz"
    same_period = False
    if path.exists():
        old_idx = pd.read_csv(path, usecols=[0], parse_dates=[0]).iloc[:, 0]
        same_period = old_idx.min() == out.index.min() and old_idx.max() == out.index.max()
    if path.exists() and same_period and not OVERWRITE:
        print(f"\n{path} exists for the same period and OVERWRITE = False -> not saved")
    else:
        out.to_csv(path)
        print(f"\nSaved {path}  ({len(out):,} hours x {out.shape[1]} columns)")

    # ---- plot: one summer and one winter week
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    for ax, start in zip(axes, ["2022-07-18", "2023-01-16"]):
        wk = out.loc[pd.Timestamp(start): pd.Timestamp(start) + pd.Timedelta(days=7)]
        ax.plot(wk.index, wk["temperature_2m_w"], label="temperature (pop.-weighted, C)")
        ax2 = ax.twinx()
        ax2.plot(wk.index, wk["shortwave_radiation_mean"], color="C1", alpha=0.6, label="radiation (W/m2)")
        ax.set_title(f"Weather, week of {start}")
        ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "34_weather_check.png", dpi=120)
    plt.show()
