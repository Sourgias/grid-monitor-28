# Electricity Demand and Renewable Generation Monitor (Greece)

MSc Data Science, International Hellenic University, project #28.

We check, adjust and judge the day-ahead forecast that the Greek transmission operator
ADMIE (IPTO) publishes for the next day, hour by hour. The quantity we forecast is **net load**:
grid-metered demand minus grid-metered wind and solar, the part that conventional plants and
imports must cover. Every forecast uses only information that was public at **12:00 on the day
before**, checked against ADMIE's publication times.

Main results (MW of net load per hour, mean absolute error, walk-forward on months the model never saw):

| Period | ADMIE as published | ADMIE minus its usual offset | Ours |
|---|---|---|---|
| Jul 2022 – Sep 2023 | 268 | 240 | 236 |
| Jan – Oct 2026 (final model, chosen on Apr 2024 – Dec 2025) | 619 | 520 | 358 |

## Repository layout

```
codes/      the scripts, numbered in the order they were written and are run
data/       prepared data (raw files are downloaded by the scripts, see below)
results/    tables written by the scripts (forecasts, scores, page data)
plots/      figures written by the scripts (created on first run)
```

The scripts find the repository folder by themselves (`codes/paths.py`), so it can be cloned
anywhere and run without editing a path.

## Quick start

```bash
pip install -r requirements.txt
cd codes
python 36_admie_error_model.py      # e.g. re-run the main model on the prepared data
```

The prepared tables, the weather files, the distribution-network files and the price file are
included, so every script from 32 on runs straight away, except 43 (needs ADMIE's raw forecast
files) and 39 (needs an ENTSO-E token). To rebuild everything from the original files, download
them first (no API key needed):

```bash
python 30_admie_download.py          # ADMIE files, Jan 2021 - Oct 2026 (~17,000 files, ~0.5 GB, a few hours)
python 31_admie_build.py             # -> data/admie/prepared/admie_hourly.csv.gz
python 34_weather_download.py        # actual weather (ERA5, Open-Meteo)
python 48_weather_forecast_download.py   # archived weather forecasts, from Apr 2024
```

## The scripts

| # | Script | What it does |
|---|---|---|
| 30 | admie_download | Downloads ADMIE's SCADA measurements and ISP forecasts through the File Download API |
| 31 | admie_build | Reads every file, puts all on Greek local time (through UTC), averages to hours, joins into one table |
| 32 | admie_check | Health check of the hourly table (gaps, jumps, clock changes, outliers) |
| 33 | admie_features | Calendar, holiday and lag features; first baselines and models |
| 34 | weather_download | Actual hourly weather (ERA5) for 5 cities and 3 wind-farm areas |
| 35 | admie_weather_model | What weather adds to the forecast (actual weather = upper bound) |
| 36 | admie_error_model | Learns ADMIE's error and adds it back (main model, 2022–23) |
| 38 | what_matters | Error measures, heatwave days, what drives demand and net load |
| 39 | entsoe_check | Compares ENTSO-E with ADMIE (needs a free ENTSO-E token, see the script) |
| 40 | risk_signal | Can bad forecast days be predicted the day before? |
| 41 | risk_rule | A two-signal warning light, chosen on 2022, checked on 2023 |
| 42 | uncertainty_band | 90% band around the forecast and hours that fall outside |
| 43 | offset_check | Is ADMIE's offset a forecast error or a difference in what is measured? |
| 44 | resmv_download | ADMIE's distribution-network renewables files |
| 45 | resmv_compare | Does distribution-network generation explain the offset? |
| 46 | mv_features | Do those measurements improve the model? |
| 47 | page_data | Data files for the web page, 2022–23 |
| 48 | weather_forecast_download | Weather forecasts as they were issued (Open-Meteo Previous Runs), from Apr 2024 |
| 49 | extension_2024_26 | The same model on Apr 2024 – Oct 2026, with real weather forecasts |
| 50 | own_forecast | A forecast without ADMIE |
| 51 | offset_reverse | Reverse-engineering ADMIE's net-load offset |
| 52 | combine | Hour-by-hour blend of the corrected and the own forecast |
| 53 | tune_2024_26 | Final model with curtailment hints, chosen on 2024–25, confirmed on 2026 |
| 54 | page_data_2024_26 | Data files for the web page, 2024–26 |
| 55 | prices | Greek day-ahead prices next to the grid data |
| 56 | price_features | Do prices help the forecast? (no) |
| 57 | split_forecast | Correct demand and renewables separately, or net load in one go? |

`common.py` holds a few helpers shared by several scripts; `paths.py` holds the folder and file paths.

## Data and sources

| Data | Source | Licence / terms |
|---|---|---|
| Grid measurements (SCADA) and day-ahead forecasts (ISP) | ADMIE / IPTO, File Download API, https://www.admie.gr/en/market/market-statistics/file-download-api | Public files of ADMIE; please cite ADMIE as the source |
| Actual weather (ERA5) and archived forecasts | Open-Meteo, https://open-meteo.com | CC BY 4.0, cite Open-Meteo (and Copernicus/ECMWF for ERA5) |
| Day-ahead prices | Ember, European Wholesale Electricity Price Data (from ENTSO-E), `data/prices/raw/Greece.csv` | CC BY 4.0, cite Ember |

Included prepared files:

- `data/admie/prepared/admie_hourly.csv.gz`: one row per hour, Jan 2021 – Oct 2026: grid-metered demand
  and wind & solar, ADMIE's first day-ahead forecast of both, and net load.
- `data/admie/prepared/admie_features.csv.gz`: model inputs built by 33.
- `data/admie/download_log.csv`: every downloaded file with its publication time.
- `data/admie_2020/prepared/admie_hourly_2020_nov_dec.csv`: the same table for Nov–Dec 2020, used only
  for the renewables-share chart (kept apart, so the models are not affected).
- `data/weather/raw/`, `data/weather/raw_forecast/`: the Open-Meteo answers as downloaded (JSON).
- `data/weather/prepared/`, `data/prices/prepared/`: hourly weather and prices on the same clock.
- `data/prices/raw/Greece.csv`: Ember's price file.
- `data/admie/raw/RESMV/`: ADMIE's distribution-network renewables files (script 44).

ADMIE's SCADA and ISP spreadsheets are not included (about 17,000 files, ~0.5 GB): script 30
downloads them again into `data/admie/raw/`.

## Notes

- Time: every table uses Greek local time, start of the hour (`timestamp_local`). The repeated
  October hour is averaged; the missing March hour stays missing.
- ADMIE's forecasts include rooftop solar, the grid meters do not; it cancels in net load, which is
  why all comparisons are on net load.
- `codes/entsoe_token.txt` (only for script 39) must never be committed; it is listed in `.gitignore`.
