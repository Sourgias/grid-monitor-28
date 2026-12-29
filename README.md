# Electricity Demand and Renewable Generation Monitor (Greece)

Every day, the Greek grid operator ADMIE (IPTO) publishes a forecast for the next day. This project measures how far off that forecast is, and corrects it using only public data.

**[Open the simulator](https://sourgias.github.io/grid-monitor-28/)**: pick a day, compare the forecasts, then reveal what happened.

**[Read the report (PDF)](https://sourgias.github.io/grid-monitor-28/report.pdf)**, which is still being completed. All the tests, including the ones that did not work, are in the **[research notes (PDF)](https://sourgias.github.io/grid-monitor-28/research_notes.pdf)**.

Student project #28, MSc in Data Science, International Hellenic University.

We forecast **net load**: demand minus wind and solar, hour by hour. It is the part of the demand that other power plants and imports have to cover. When it is negative, renewables produce more than the grid needs. We call this a **surplus**.

![Net load on 6 June 2026: ADMIE's forecast, our Model 1 with its likely range, and what happened](docs/example_day.png)

*6 June 2026, a typical day of that year. ADMIE missed by 634 MW on average and Model 1 by 339.*

## Results

Average miss in MW (mean absolute error). Lower is better.

| Forecast | Validation<br>Apr 2024 – Dec 2025 | Test<br>Jan – Oct 2026 | New data<br>1 Nov – 8 Dec 2026 |
|---|---:|---:|---:|
| Same hour last week | 1,131 | 1,209 | 1,325 |
| ADMIE, as published | 387 | 615 | 482 |
| Simple rule, no machine learning | 309 | 396 | 400 |
| Similar days | 316 | 397 | 376 |
| **Model 1, our main model** | **294** | **352** | **321** |
| Model 2, an experiment | 295 | 339 | 318 |

- Model 1's error is **24%, 43% and 33% smaller** than ADMIE's in the three periods. The 95% intervals are 20–29%, 36–49% and 22–43%.
- **Most of the gain is simple.** In the test period, the simple rule gives about five sixths of it. On the new data it gives only about half.
- All forecasts are scored on the same hours (22,080 in total). Our models forecast each month after training only on earlier months, with information that was public at **12:00 on the day before**.

### The forecasts

- **Simple rule:** ADMIE's forecast minus its usual error for that hour, and never below −350 MW.
- **Similar days:** ADMIE's forecast, corrected with what happened on past days with similar conditions.
- **Model 1:** learns ADMIE's error from the calendar, ADMIE's own forecast, its recent errors and the weather forecast. It is the average of a Ridge regression and boosted trees.
- **Model 2:** the average of Model 1 and a neural network (LSTM).

## What to be careful about

- **Model 2 was chosen after we had seen the 2026 results,** so its test score is not a clean test. That is why we call it an experiment.
- **2026 was not completely untouched for Model 1 either.** It was tuned on the validation period only. But another version passed our selection rule by a small margin, and we left it out because of a condition we wrote after seeing 2026. The idea for the −350 MW limit of the simple rule also came after seeing 2026, although its value was chosen on the validation period.
- **The correction can get old.** In 2026 ADMIE's forecast changed, and Model 1 corrected too much in some hours with a large surplus.
- **Part of ADMIE's miss may be a difference in definition.** Its forecasts include rooftop solar and small local parks. The grid meters do not see them. They appear only as lower demand. We compare net load for this reason, but we don't know how large the remaining difference is.
- **Eight measured hours are broken** (20 October 2025, 18:00–23:00, and 10 January 2026, 16:00–17:00). They are still in the scores above. Without them, no score changes by more than about 2 MW (script 118).
- **The new data cover only 38 days.**
- **This is a prototype.** It replays past days and does not run live. We are not connected with ADMIE.

## Quick start

You need Python 3 and about 200 MB of free space, plus the Python packages. Tested with Python 3.13.

```bash
git clone https://github.com/Sourgias/grid-monitor-28.git
cd grid-monitor-28
pip install -r requirements.txt
cd codes
python 120_simple_rule.py       # the results table above, in results/page_scores.csv
python 121_report_figures.py    # yearly numbers and figures, in results/ and plots/
```

Both scripts run in under a minute, because the prepared data and all forecasts are included. Run the scripts from inside `codes/`. They find all other folders by themselves.

### Train the models again

```bash
python 36_admie_error_model.py                # first version, 1-2 minutes
python 70_tune_c2.py --fresh-end 2026-12-08   # Model 1, about 30-60 minutes
```

Two things to know first:

- Scripts write over their files in `results/`. `git checkout -- results` brings the original files back. Script 54 also writes an older version of the page data. Run 119, then 120, to get the current one.
- Some scripts have a `--fresh-end` option. Use `--fresh-end 2026-12-08`, otherwise their forecasts stop in October 2026 and the later scripts miss data.

The LSTM scripts (58, 59, 67, 71, 74) also need PyTorch: `pip install torch`. They can take hours without a graphics card. **Don't run 59 or 74 without PyTorch.** They then use a simple stand-in model, and write its numbers over the real results.

### Download the original data again

This is not needed for the steps above. ADMIE's files are about 17,000 spreadsheets (about 0.5 GB) and take a few hours. No API key is needed.

```bash
python 30_admie_download.py --end 2026-12-10            # measurements and forecasts
python 31_admie_build.py                                # one hourly table
python 34_weather_download.py                           # weather that happened
python 48_weather_forecast_download.py --end 2026-12-09 # weather forecasts, as issued
python 33_admie_features.py                             # model inputs
```

## Folders

```
codes/      the scripts, numbered in the order they were written
data/       prepared data, and the original files that are small enough to include
docs/       the simulator page, the report, the research notes and the picture on this page
results/    tables and forecasts written by the scripts
plots/      figures; created when you run the scripts
```

## Data

| Data | Source | Terms |
|---|---|---|
| Measured demand, wind and solar; day-ahead forecasts; imbalance prices and switch-off orders | ADMIE / IPTO, [File Download API](https://www.admie.gr/en/market/market-statistics/file-download-api) | Public files, © IPTO. We found no reuse licence on ADMIE's site (checked 29 December 2026). This repository includes prepared tables made from them. Cite ADMIE, and check with them before you reuse the data |
| Weather that happened (ERA5) and past weather forecasts | [Open-Meteo](https://open-meteo.com) | CC BY 4.0. Cite Open-Meteo, and Copernicus/ECMWF for ERA5 |
| Day-ahead prices | [Ember](https://ember-energy.org), European Wholesale Electricity Price Data, from ENTSO-E | CC BY 4.0. Cite Ember |

### Main files

| File | Rows | Period | What it is |
|---|---:|---|---|
| `data/admie/prepared/admie_hourly.csv.gz` | 52,051 | Jan 2021 – 9 Dec 2026 | Measurements and ADMIE's forecasts, one row per hour |
| `data/admie/prepared/admie_features.csv.gz` | 50,394 | Jan 2021 – 9 Dec 2026 | Inputs for the models |
| `data/weather/prepared/weather_hourly.csv.gz` | 51,402 | Dec 2020 – Oct 2026 | Weather that happened |
| `data/weather/prepared/weather_forecast_hourly.csv.gz` | 23,589 | Apr 2024 – 9 Dec 2026 | Weather forecasts, as they were issued |
| `data/prices/prepared/prices_hourly.csv.gz` | 37,988 | Jul 2022 – Oct 2026 | Day-ahead prices |
| `data/imbalance/prepared/imbalance_hourly.csv.gz` | 23,686 | Apr 2024 – 13 Dec 2026 | Imbalance prices and switch-off orders |
| `results/page_hourly_all.csv` | 33,406 | Jul 2022 – 8 Dec 2026, with gaps | All forecasts next to what happened. **Start here** if you only want to look at the results |

### Columns of `admie_hourly.csv.gz`

| Column | Meaning | Type |
|---|---|---|
| `timestamp_local` | Start of the hour, Greek time | – |
| `load_scada` | Demand on the main grid, MW | Measured |
| `res_scada` | Wind and solar on the main grid, MW | Measured |
| `crete_cable` | Load on the AC cables to Crete, MW | Measured |
| `load_fc` | Demand, ADMIE's first day-ahead forecast, MW | Forecast |
| `res_fc` | Renewables, ADMIE's first day-ahead forecast, MW | Forecast |
| `residual_actual` | Net load: `load_scada` − `res_scada` | Calculated from measurements |
| `residual_fc` | Net load: `load_fc` − `res_fc` | Calculated from forecasts |
| `embedded_pv_est` | `load_fc` − `load_scada`, used only as a check. **Despite its name, it is not a measurement or a reliable estimate of rooftop solar** | Mixed |

### Columns of `page_hourly_all.csv`

| Column | Meaning |
|---|---|
| `date`, `hour` | Day, and hour from 0 to 23, Greek time |
| `load_actual`, `res_actual`, `net_actual` | Measured demand, wind and solar, and net load, MW |
| `net_admie` | ADMIE's net load forecast, MW |
| `net_admie_bias` | The same, without its usual error for that hour |
| `net_ours` | Model 1. Before October 2023, our first and simpler version |
| `net_m2`, `net_sim`, `net_week` | Model 2, Similar days, Same hour last week |
| `band_lo`, `band_hi` | Likely range of Model 1, meant to hold 90% of the hours. `lo_` and `hi_` columns give the range of the other forecasts |
| `outside` | 1 if the measured value fell outside the likely range |
| `price` | Day-ahead price, EUR/MWh |

### Clock and missing values

- All tables use Greek local time. ADMIE's forecast files are in Central European time, one hour behind, so everything goes through UTC first.
- The missing hour in March stays missing. The repeated hour in October is averaged into one.
- An empty cell means that the value is missing. It never means zero. Missing measurements are never filled with forecasts.

## The scripts

These are the main ones:

| # | Script | What it does |
|---|---|---|
| 30 | `admie_download` | Downloads ADMIE's files |
| 31 | `admie_build` | Turns them into one hourly table |
| 32 | `admie_check` | Checks the table for gaps, jumps and impossible values |
| 33 | `admie_features` | Builds the model inputs and the first baselines |
| 34, 48 | `weather_download`, `weather_forecast_download` | Weather that happened, and past weather forecasts |
| 36 | `admie_error_model` | First version of the correction, 2022–23 |
| 53 | `tune_2024_26` | The correction for 2024–26, before tuning |
| 60 | `analog` | Similar days |
| 70 | `tune_c2` | **Model 1** |
| 71 | `lstm_ensemble` | **Model 2** |
| 107 | `seasonal_baseline` | Same hour last week, and other simple baselines |
| 108 | `frozen_candidates` | The final models on the same hours |
| 114 | `real_cost` | What the forecast errors cost at real prices |
| 118 | `broken_hours` | What the eight broken hours change |
| 119 | `page_data_two_models` | Data for our simulator page |
| 120 | `simple_rule` | The simple rule |
| 121 | `report_figures` | Numbers and figures for the report |
| 122 | `green_hours` | Can a household use the forecast? |
| 123 | `web_page_data` | Puts the page tables into `docs/data.js`, for the simulator |
| 124 | `report_checks` | Checks behind the report: time zone, expected against real surplus, cost of the simple rule |

`paths.py` holds the folder and file paths, and `common.py` a few helpers.

<details>
<summary><b>All other scripts</b>, including the ideas that did not work</summary>

**Data and definitions**

| # | Script | What it does |
|---|---|---|
| 39 | `entsoe_check` | Compares ADMIE's data with ENTSO-E. Needs a free ENTSO-E token |
| 43 | `offset_check` | Is ADMIE's usual error a mistake, or a difference in what is measured? Needs ADMIE's original files |
| 44 | `resmv_download` | Downloads ADMIE's files on renewables in the local networks |
| 45 | `resmv_compare` | Do those renewables explain ADMIE's usual error? |
| 51 | `offset_reverse` | Looks for the origin of ADMIE's usual error |
| 55 | `prices` | Day-ahead prices next to the grid data |
| 113 | `imbalance_build` | Imbalance prices and switch-off orders in one table. Needs its own download, see the script |

**2022–23: first version, warnings and likely range**

| # | Script | What it does |
|---|---|---|
| 35 | `admie_weather_model` | What does weather add to the forecast? |
| 38 | `what_matters` | What drives demand and net load |
| 40, 41 | `risk_signal`, `risk_rule` | Can bad days be predicted the day before? |
| 42 | `uncertainty_band` | The likely range around the forecast |
| 46 | `mv_features` | Do local-network measurements help the model? |
| 47 | `page_data` | Data for the page, 2022–23 |

**2024–26: attempts to improve the forecast**

| # | Script | What it does |
|---|---|---|
| 49 | `extension_2024_26` | The first version on new years, with real weather forecasts |
| 50 | `own_forecast` | A forecast without ADMIE |
| 52, 69 | `combine`, `combine_c2_own` | Combines the correction with the forecast that does not use ADMIE |
| 54 | `page_data_2024_26` | Data for the page, 2024–26 (replaced by 119) |
| 56 | `price_features` | Do prices help the forecast? |
| 57 | `split_forecast` | Correct demand and renewables separately? |
| 58, 59, 67 | `lstm`, `lstm_plus`, `lstm_tune` | Neural networks, and their tuning |
| 61 | `committee` | Combines forecasts by how good each has been |
| 62, 63 | `split_analog`, `analog_feature` | Similar days for demand only, and as a model input |
| 64, 65 | `analog_weights`, `weights_explore` | Tuned weights for similar days |
| 66 | `error_analysis` | Where the remaining error is |
| 72 | `same_hours_check` | The LSTM candidates on the same hours |
| 74, 75 | `lstm_blend_tuned`, `blend_by_surplus` | Another LSTM blend, and where it helps |
| 76 | `adaptive_switch` | A rule that adapts to ADMIE's changes |
| 87, 103, 104 | `c2_recency_weights`, `c2_downweight_2025`, `c2_similarity_weights` | Model 1 with different weights on past months |
| 88 | `c2_surplus_error_input` | Model 1 with ADMIE's recent surplus error as an input |
| 89 | `two_models_leaderboard` | An earlier comparison on the same hours |
| 105 | `where_104_loses` | Where the version of script 104 is worse |

**How ADMIE's error behaves**

| # | Script | What it does |
|---|---|---|
| 80, 81 | `admie_change`, `admie_learning` | Did ADMIE's forecast change in 2026? |
| 82, 83, 84 | `calm_hours_by_time`, `night_split`, `late_evening_split` | Errors without a surplus, by time of day |
| 85 | `crete_step` | Did the error change on 17 December 2025? |
| 86 | `night_power_curves` | Renewables against wind speed, at night |
| 100, 102 | `admie_history`, `admie_same_quarters` | ADMIE's error since 2021 |
| 101 | `admie_worst_days` | ADMIE's worst days, and what happened on them |
| 106 | `weather_surprise` | How much of the miss is unexpected weather? |
| 112 | `why_2026_is_harder` | Worse models, or more difficult hours? |
| 115 | `curtailment_flag` | Do switch-off orders explain the miss? |
| 116 | `price_driven_cuts` | Is the miss larger when prices are zero or below? |

**Use and cost**

| # | Script | What it does |
|---|---|---|
| 109 | `where_models_differ` | Model 1 against Model 2, by kind of hour |
| 110 | `yes_no_surplus` | Is it enough to know that there will be a surplus? |
| 111 | `cost_both_sides` | Which model is cheaper when one mistake costs more? |
| 117 | `money_model` | Can a buyer save money with the forecast? |

</details>

## Using this work

The team has not chosen a licence for the code yet, so please [open an issue](https://github.com/Sourgias/grid-monitor-28/issues) before you reuse it. The data keep the terms of their sources, listed above. If you find a mistake, please open an issue for that too.
