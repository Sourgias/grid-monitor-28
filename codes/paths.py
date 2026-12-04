"""
paths.py  -  where everything is

The project folder is found from the location of this file, so the repository can be
cloned anywhere and every script works without editing a path.

    <repository>/                  <- PROJECT_DIR
        codes/paths.py             <- this file
        data/                      <- DATA_DIR (admie/, weather/, prices/, raw/)
        results/                   <- RESULTS_DIR (tables written by the scripts)
        plots/                     <- PLOTS_DIR (figures written by the scripts)
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"

# prepared tables that several scripts read
ADMIE_HOURLY = DATA_DIR / "admie" / "prepared" / "admie_hourly.csv.gz"         # 31_admie_build.py
ADMIE_FEATURES = DATA_DIR / "admie" / "prepared" / "admie_features.csv.gz"     # 33_admie_features.py
WEATHER_HOURLY = DATA_DIR / "weather" / "prepared" / "weather_hourly.csv.gz"   # 34_weather_download.py
PRED_36 = RESULTS_DIR / "36_predictions.csv.gz"                                # 36_admie_error_model.py

if __name__ == "__main__":
    for name in ["PROJECT_DIR", "DATA_DIR", "ADMIE_HOURLY", "ADMIE_FEATURES", "WEATHER_HOURLY", "PRED_36"]:
        p = globals()[name]
        print(f"{name:15s} {p}  ({'found' if p.exists() else 'not found'})")
