"""
common.py  -  small helpers and settings shared by several scripts
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

# Weather locations (34_weather_download.py, 48_weather_forecast_download.py).
# Demand sites (mainland; the ADMIE load is "without Crete"): lat, lon, weight = approx. metro population (millions)
DEMAND_SITES = {
    "athens":       (37.98, 23.73, 3.75),
    "thessaloniki": (40.64, 22.94, 1.09),
    "patras":       (38.25, 21.73, 0.21),
    "larissa":      (39.64, 22.42, 0.16),
    "ioannina":     (39.66, 20.85, 0.11),
}
# Sites in windy areas with many wind farms: lat, lon (simple mean of their wind speed)
WIND_SITES = {
    "evia":         (38.60, 24.10),
    "thrace":       (40.95, 25.90),
    "arcadia":      (37.50, 22.30),
}


def read(path):
    """Read a CSV with a time index, sorted, without duplicated timestamps."""
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    return df[~df.index.duplicated()]


def at(series, when):
    """Value of `series` at the timestamps `when` (NaN where there is none)."""
    return series.reindex(when).to_numpy()


def on_days(index, days):
    """True where index falls on one of `days` (compared as YYYY-MM-DD text, so it works the
    same whatever datetime unit the installed pandas version uses)."""
    want = {pd.Timestamp(d).strftime("%Y-%m-%d") for d in days}
    return np.asarray(pd.DatetimeIndex(index).strftime("%Y-%m-%d").isin(list(want)))


def in_period(s, p):
    """Rows of `s` from day p[0] to day p[1], both included."""
    return s[(s.index >= pd.Timestamp(p[0])) & (s.index < pd.Timestamp(p[1]) + pd.Timedelta(days=1))]


def load_script(filename):
    """Import another numbered script of this folder (e.g. "36_admie_error_model.py") as a module,
    to reuse its functions. Its main() is not run."""
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
