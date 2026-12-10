r"""
48_weather_forecast_download.py  -  REAL day-ahead weather forecasts for 2024-26
----------------------------------------------------------------------------------------------
Reads   : nothing (downloads from the free Open-Meteo "Previous Runs API", no key needed)
Writes  : data\weather\raw_forecast\<site>_<year>.json        raw answers, kept as downloaded
          data\weather\prepared\weather_forecast_hourly.csv.gz one row per LOCAL hour, same columns as
                                                              weather_hourly.csv.gz (script 34) + a
                                                              suffix: _fc2 (fair) and _fc1 (optimistic)
Run     : once, with internet. Re-running reuses the raw files (OVERWRITE = False).

WHY
  Script 34 uses ERA5 = the weather that ACTUALLY happened. Using it for the forecast day is a "perfect
  weather forecast" upper bound, not something anyone has at 12:00 of the day before. The Previous Runs
  API keeps old model runs from January 2024, so for 2024-26 we can use the weather forecast that
  really existed.

WHICH RUN (no peeking)
  Our forecast is made at 12:00 Greek time of day D-1 for the 24 hours of day D.
    _previous_day2 = the value forecast ~48 h before the valid hour. For every hour of D this run is
                     older than 12:00 of D-1  ->  FAIR (slightly pessimistic: a newer run existed).
    _previous_day1 = forecast ~24 h before the valid hour. For the evening hours of D this run is
                     NEWER than 12:00 of D-1  ->  slightly OPTIMISTIC; kept only to compare.
  Script 49 uses _fc2 for the honest result and reports _fc1 / ERA5 as upper bounds.

Same sites and weights as script 34, same clock handling (UTC -> Europe/Athens local hour start,
the repeated October hour averaged into one row, radiation moved one hour back).
"""

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from paths import PROJECT_DIR
from common import DEMAND_SITES, WIND_SITES

# ---------------------------------------------------------------- settings
OVERWRITE = False
START, END = "2024-01-01", "2026-10-31"
MODEL = "auto"            # "auto" = try the models below on a few dates and use the one whose archive
                          # starts earliest; or name one: None (best match), "ecmwf_ifs025", ...
# ("best match" returned only nulls for January 2024, so the archive start depends on the model)
MODELS_TO_TRY = [None, "ecmwf_ifs025", "gfs_seamless", "icon_seamless"]
PROBE_DATES = ["2024-01-15", "2024-04-15", "2024-07-15", "2024-10-15", "2025-01-15", "2025-07-15"]
PAUSE_S = 2.0             # between requests: the free API refuses "too many concurrent requests"
TZ = "Europe/Athens"
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
# only what the models use (fewer variables = faster answers; a full year of 18 columns timed out)
BASE_VARS = ["temperature_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m", "wind_speed_100m"]
LEADS = {"fc2": "_previous_day2", "fc1": "_previous_day1"}


RAW_DIR = PROJECT_DIR / "data" / "weather" / "raw_forecast"
OUT_DIR = PROJECT_DIR / "data" / "weather" / "prepared"
ERA5_FILE = OUT_DIR / "weather_hourly.csv.gz"


# ---------------------------------------------------------------- 1. download (one request per site and year)
def month_chunks(start, end):
    """one request per month: a whole year in one request timed out on the Previous Runs API"""
    a = pd.Timestamp(start)
    while a <= pd.Timestamp(end):
        b = min(a + pd.offsets.MonthEnd(0), pd.Timestamp(end))
        yield a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")
        a = b + pd.Timedelta(days=1)


def get_json(url, what):
    """one request; waits a minute when Open-Meteo says it is busy, gives up after 5 tries"""
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            if e.code == 400:
                raise RuntimeError(f"{what}: Open-Meteo refused the request: {msg}")
            wait = 60 if (e.code == 429 or "concurrent" in msg.lower()) else 30
            print(f"  {what}: attempt {attempt} got HTTP {e.code} ({msg[:80]}); waiting {wait} s")
            time.sleep(wait)
        except Exception as e:
            print(f"  {what}: attempt {attempt} failed ({e}); waiting 60 s")
            time.sleep(60)
    raise RuntimeError(f"Could not download {what}")


def probe():
    """share of non-missing values per model and date (Athens, one day, two variables)"""
    lat, lon, _ = DEMAND_SITES["athens"]
    rows = {}
    for m in MODELS_TO_TRY:
        label = m or "best match"
        rows[label] = {}
        for d in PROBE_DATES:
            params = {"latitude": lat, "longitude": lon, "start_date": d, "end_date": d, "timezone": "GMT",
                      "hourly": "temperature_2m_previous_day2,wind_speed_100m_previous_day2"}
            if m:
                params["models"] = m
            try:
                h = get_json(f"{URL}?{urllib.parse.urlencode(params)}", f"probe {label} {d}")["hourly"]
                ok = min(sum(v is not None for v in h[k]) / len(h[k]) for k in h if k != "time")
            except Exception as e:
                print(f"  probe {label} {d}: {e}")
                ok = float("nan")
            rows[label][d] = ok
            time.sleep(PAUSE_S)
    table = pd.DataFrame(rows).T
    print("\nshare of hours with data (1.00 = complete), temperature AND wind at 100 m:")
    print(table.round(2).to_string())
    # the model whose archive is complete from the earliest probe date onwards
    best, best_start = None, None
    for label, r in table.iterrows():
        good = [d for d in PROBE_DATES if r[d] >= 0.9]
        if good and all(r[d] >= 0.9 for d in PROBE_DATES if d >= good[0]):
            if best_start is None or good[0] < best_start:
                best, best_start = label, good[0]
    return best, best_start


def download(name, lat, lon, a, b):
    path = RAW_DIR / f"{name}_{a[:7]}.json"
    if path.exists() and not OVERWRITE:
        old = json.loads(path.read_text(encoding="utf-8"))
        t = old.get("hourly", {}).get("time", [])
        if t and t[0][:10] <= a and t[-1][:10] >= b:
            return old
    params = {"latitude": lat, "longitude": lon, "start_date": a, "end_date": b, "timezone": "GMT",
              "hourly": ",".join(v + suf for v in BASE_VARS for suf in LEADS.values())}
    if MODEL:
        params["models"] = MODEL
    data = get_json(f"{URL}?{urllib.parse.urlencode(params)}", f"{name} {a[:7]}")
    path.write_text(json.dumps(data), encoding="utf-8")
    print(f"  {name:<13} {a[:7]}: {len(data['hourly']['time']):,} hours")
    time.sleep(PAUSE_S)                                # free API: stay well under the rate limit
    return data


def site_frame(name, lat, lon):
    parts = []
    for a, b in month_chunks(START, END):
        h = download(name, lat, lon, a, b)["hourly"]
        parts.append(pd.DataFrame({k: v for k, v in h.items() if k != "time"},
                                  index=pd.to_datetime(h["time"]).tz_localize("UTC")))
    df = pd.concat(parts).astype(float)
    df = df[~df.index.duplicated()]
    rad = [c for c in df.columns if "radiation" in c]
    df[rad] = df[rad].shift(-1)                      # same as 34: value at 13:00 covers 12:00-13:00
    df.index = df.index.tz_convert(TZ).tz_localize(None)
    return df.groupby(level=0).mean()                # repeated October hour -> one averaged row


# ---------------------------------------------------------------- 2. main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download the weather forecasts as issued (Open-Meteo Previous Runs).")
    ap.add_argument("--end", default=END, help=f"last day (default {END})")
    END = ap.parse_args().end
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL == "auto":
        print("Which weather model has an archive of old forecasts, from when?")
        best, best_start = probe()
        if best is None:
            raise SystemExit("No model has complete data on the probe dates: try again later, or set MODEL by hand.")
        MODEL = None if best == "best match" else best
        START = max(START, best_start[:8] + "01")       # from the first month the archive is complete
        print(f"\n-> using {best}, from {START}. (Set MODEL = {MODEL!r} to skip this check next time.)")
        RAW_DIR = RAW_DIR / (MODEL or "best_match")      # keep each model's files apart
        RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading demand sites")
    demand = {n: site_frame(n, la, lo) for n, (la, lo, _) in DEMAND_SITES.items()}
    print("Downloading wind sites")
    wind = {n: site_frame(n, la, lo) for n, (la, lo) in WIND_SITES.items()}

    w = pd.Series({n: v[2] for n, v in DEMAND_SITES.items()})
    w = w / w.sum()
    out = pd.DataFrame(index=demand["athens"].index)
    for tag, suf in LEADS.items():                   # same column names as 34, + _fc2 / _fc1
        col = lambda v: v + suf
        for v in ["temperature_2m", "cloud_cover"]:
            out[f"{v}_w_{tag}"] = sum(demand[n][col(v)] * w[n] for n in demand)
        out[f"shortwave_radiation_mean_{tag}"] = pd.concat([demand[n][col("shortwave_radiation")] for n in demand],
                                                           axis=1).mean(axis=1)
        out[f"wind_speed_100m_windsites_{tag}"] = pd.concat([wind[n][col("wind_speed_100m")] for n in wind],
                                                            axis=1).mean(axis=1)
        out[f"wind_speed_10m_w_{tag}"] = sum(demand[n][col("wind_speed_10m")] * w[n] for n in demand)
        out[f"temp_athens_{tag}"] = demand["athens"][col("temperature_2m")]
        out[f"temp_thessaloniki_{tag}"] = demand["thessaloniki"][col("temperature_2m")]
        out[f"hdh_{tag}"] = (16 - out[f"temperature_2m_w_{tag}"]).clip(lower=0)
        out[f"cdh_{tag}"] = (out[f"temperature_2m_w_{tag}"] - 24).clip(lower=0)
    out.index.name = "timestamp_local"

    # ---- checks
    print("\n=== checks")
    print("hours:", len(out), " from", out.index.min(), "to", out.index.max())
    miss = out.isna().mean().sort_values(ascending=False)
    print("share missing (worst 6 columns):\n", miss.head(6).round(3).to_string())
    print("  (a column almost all missing = this model has no such variable -> try another MODEL)")
    if ERA5_FILE.exists():                           # how good were the forecasts? (vs what happened)
        era = pd.read_csv(ERA5_FILE, parse_dates=["timestamp_local"]).set_index("timestamp_local")
        j = out.join(era, how="inner")
        print(f"\nhours that also have ERA5: {len(j):,}")
        print(f"{'variable':<28}{'MAE fc2':>9}{'MAE fc1':>9}{'corr fc2':>10}")
        for v in ["temperature_2m_w", "shortwave_radiation_mean", "wind_speed_100m_windsites", "cloud_cover_w"]:
            if v in j:
                e2 = (j[f"{v}_fc2"] - j[v]).abs().mean()
                e1 = (j[f"{v}_fc1"] - j[v]).abs().mean()
                print(f"{v:<28}{e2:9.2f}{e1:9.2f}{j[f'{v}_fc2'].corr(j[v]):10.3f}")
        print("  expect: fc1 a bit better than fc2, both clearly worse than 0 (ERA5 is the 'truth')")
    else:
        print(f"\n{ERA5_FILE} not found: run 34 (with END = 2026-10-31) to compare with what happened")

    path = OUT_DIR / "weather_forecast_hourly.csv.gz"
    out.round(2).to_csv(path)
    print(f"\nSaved {path}  ({len(out):,} hours x {out.shape[1]} columns)")
