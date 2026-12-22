r"""
86_night_power_curves.py  -  night "power curves": ADMIE's renewables forecast vs measured renewables, by wind speed
-------------------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31); data\weather\prepared\weather_hourly.csv.gz (ERA5, 34) and
          weather_forecast_hourly.csv.gz (48)
Writes  : results\86_power_curves.csv, results\86_gap_by_wind.csv

WHY
  83-85: at night (0-5h, no sun) ADMIE's renewables forecast is above measured renewables, and the gap grew
  by about 100 MW from about Dec 2025 (bias +268 -> +367, Jan-Oct 2025 vs 2026). The SHAPE of the gap
  against wind speed points to the kind of cause (ADMIE's model is never seen):
    ADMIE's curve up, measured curve unchanged  -> ADMIE assumes capacity that does not show in the measurement
    ADMIE's curve unchanged, measured curve down -> output lost (curtailment, outages, parks out of the measurement)
    same gap at every wind speed, also calm      -> not about wind: a fixed amount (other source or accounting)
    gap only at high wind                        -> something caps output (curtailment, grid limits)
  Real wind capacity grew about 6% a year, so BOTH curves may rise a little; what matters is the gap.

WHAT IT DOES (description only, period already seen; changes no model)
  Night hours 0-5, Jan-Oct 2025 vs Jan-Oct 2026 (ERA5 wind ends 31 Oct 2026).
  Wind = mean 100 m wind speed at the wind-farm sites. Main: ERA5 (what actually blew). Check: the day-ahead
  weather forecast (_fc1), closer to what a forecaster had.
  Wind bins of 2 m/s (0-2, 2-4, ... , 22+). Per bin and year: hours, mean ADMIE renewables forecast (res_fc),
  mean measured renewables (res_scada), gap = res_fc - res_scada.
  Then: change of each curve and of the gap, 2026 - 2025, per bin, with 90% day-block bootstrap intervals
  for the gap change.

Run:  python 86_night_power_curves.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
WEATHER = PROJECT_DIR / "data" / "weather" / "prepared"
EDGES = list(range(0, 24, 2)) + [99]

m36 = load_script("36_admie_error_model.py")


def boot_gap_change(a, b, n=1000, seed=86):
    """90% day-block bootstrap interval of mean gap in b minus mean gap in a."""
    rng = np.random.default_rng(seed)
    da = a.groupby(a.index.date).agg(["sum", "size"]).to_numpy()
    db = b.groupby(b.index.date).agg(["sum", "size"]).to_numpy()
    out = np.empty(n)
    for i in range(n):
        xa = da[rng.integers(0, len(da), len(da))]
        xb = db[rng.integers(0, len(db), len(db))]
        out[i] = xb[:, 0].sum() / xb[:, 1].sum() - xa[:, 0].sum() / xa[:, 1].sum()
    return np.percentile(out, [5, 95])


def curves(d, wind_col):
    d = d.copy()
    d["bin"] = pd.cut(d[wind_col], EDGES, right=False, labels=[f"{a}-{b}" if b < 99 else f"{a}+" for a, b in zip(EDGES[:-1], EDGES[1:])])
    rows = []
    for b, x in d.groupby("bin", observed=True):
        a25, a26 = x[x.year == 2025], x[x.year == 2026]
        r = {"wind (m/s)": b, "hours 2025": len(a25), "hours 2026": len(a26),
             "ADMIE fc 2025": a25.res_fc.mean(), "ADMIE fc 2026": a26.res_fc.mean(),
             "measured 2025": a25.res_scada.mean(), "measured 2026": a26.res_scada.mean(),
             "gap 2025": a25.gap.mean(), "gap 2026": a26.gap.mean()}
        r["ADMIE fc change"] = r["ADMIE fc 2026"] - r["ADMIE fc 2025"]
        r["measured change"] = r["measured 2026"] - r["measured 2025"]
        r["gap change"] = r["gap 2026"] - r["gap 2025"]
        if len(a25) >= 30 and len(a26) >= 30:
            r["gap ch 90% low"], r["gap ch 90% high"] = boot_gap_change(a25.gap, a26.gap)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 240)
    h = m36.read(m36.HOURLY_FILE)
    era = pd.read_csv(WEATHER / "weather_hourly.csv.gz", usecols=["timestamp_local", "wind_speed_100m_windsites"],
                      parse_dates=["timestamp_local"]).set_index("timestamp_local")
    fc = pd.read_csv(WEATHER / "weather_forecast_hourly.csv.gz",
                     usecols=["timestamp_local", "wind_speed_100m_windsites_fc1"],
                     parse_dates=["timestamp_local"]).set_index("timestamp_local")
    d = h[["res_fc", "res_scada"]].join(era, how="inner").join(fc, how="left").dropna(subset=["res_fc", "res_scada", "wind_speed_100m_windsites"])
    d = d[(d.index.hour <= 5) & (d.index.month <= 10) & d.index.year.isin([2025, 2026])]
    d["gap"] = d.res_fc - d.res_scada
    d["year"] = d.index.year

    print(f"Night hours 0-5, Jan-Oct: {int((d.year == 2025).sum())} (2025), {int((d.year == 2026).sum())} (2026)")
    print(f"Mean gap (ADMIE renewables forecast - measured): 2025 {d[d.year == 2025].gap.mean():.0f}, "
          f"2026 {d[d.year == 2026].gap.mean():.0f} MW\n")

    A = curves(d, "wind_speed_100m_windsites")
    A.to_csv(RESULTS / "86_power_curves.csv", index=False)
    print("1. By ACTUAL wind (ERA5) at the wind-farm sites, night 0-5h, Jan-Oct (MW):")
    print(A.round(0).to_string(index=False))

    B = curves(d.dropna(subset=["wind_speed_100m_windsites_fc1"]), "wind_speed_100m_windsites_fc1")
    B.to_csv(RESULTS / "86_gap_by_wind.csv", index=False)
    print("\n2. Check: by FORECAST wind (day-ahead weather forecast, _fc1), gap only (MW):")
    print(B[["wind (m/s)", "hours 2025", "hours 2026", "gap 2025", "gap 2026", "gap change",
             "gap ch 90% low", "gap ch 90% high"]].round(0).to_string(index=False))
    print("\nSaved results\\86_*.csv")


if __name__ == "__main__":
    main()
