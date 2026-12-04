r"""
43_offset_check.py  -  is ADMIE's "bias" a forecasting error, or a difference in what is measured?
------------------
Needs:    31_admie_build.py (same folder, its file readers are reused)
          data\admie\raw\ISP1DayAhead*Forecast\*_02.xlsx  (second forecast version, 13:20 of D-1)
          data\admie\prepared\admie_hourly.csv.gz        (31, first version _01 + SCADA)
Produces: results\43_offset_versions.csv   offsets of version _01 and _02 vs SCADA
          results\43_offset_wind.csv       night-time wind & solar gap by wind level

Finding that started this: ADMIE's net-load forecast is on average ~130-170 MW BELOW the
grid-metered (SCADA) net load, at every hour. Two checks:
  1. Does the later version (_02, published 13:20 of D-1) have the same offset?
     A forecasting error should shrink with more information; a definition difference should not.
  2. At night (00-05h, no solar at all) ADMIE's wind & solar forecast is above the SCADA wind &
     solar. If that were a wind-forecast error, it would grow with wind. If it is a block of
     generation the forecast includes and the SCADA file does not (e.g. distribution-connected
     small hydro, biogas/biomass, small wind), it would stay roughly constant.
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from paths import PROJECT_DIR, ADMIE_HOURLY
from common import load_script

b31 = load_script("31_admie_build.py")

RAW = PROJECT_DIR / "data" / "admie" / "raw"
HOURLY = ADMIE_HOURLY
RESULTS = PROJECT_DIR / "results"
START, END = "2022-07-01", "2023-10-01"
NIGHT = [0, 1, 2, 3, 4]


def read_version(cat, version="02"):
    out = []
    for f in sorted(glob.glob(str(RAW / cat / f"*_{version}.xlsx"))):
        day = pd.to_datetime(Path(f).name[:8])
        if not (pd.Timestamp(START) - pd.Timedelta(days=1) <= day < pd.Timestamp(END)):
            continue
        try:
            out.append(b31.forecast_series(f))
        except Exception as e:                      # a broken file is skipped, not fatal
            print(f"  ! {Path(f).name}: {e}")
    s = pd.concat(out)
    if s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    return s[~s.index.duplicated()]


def main():
    RESULTS.mkdir(exist_ok=True)
    h = pd.read_csv(HOURLY, index_col=0, parse_dates=True)
    h = h[~h.index.duplicated()]
    h = h[(h.index >= START) & (h.index < END)]

    # ---- 1. version _01 vs _02
    print("Reading the second forecast version (_02) ...")
    J = h.join(pd.DataFrame({"load_fc2": read_version("ISP1DayAheadLoadForecast"),
                             "res_fc2": read_version("ISP1DayAheadRESForecast")}), how="inner")
    J = J.dropna(subset=["load_fc2", "res_fc2", "load_fc", "res_fc", "load_scada", "res_scada"])
    J["net_fc2"] = J["load_fc2"] - J["res_fc2"]
    night = np.isin(J.index.hour, NIGHT)
    rows = []
    for lab, m in (("Night 00-05h", night), ("Other hours", ~night), ("All hours", np.ones(len(J), bool))):
        x = J[m]
        for v, nf, rf in (("_01 (09:20)", "residual_fc", "res_fc"), ("_02 (13:20)", "net_fc2", "res_fc2")):
            rows.append({"hours": lab, "version": v,
                         "net_offset_MW": (x[nf] - x["residual_actual"]).mean(),
                         "net_MAE_MW": (x[nf] - x["residual_actual"]).abs().mean(),
                         "res_gap_MW": (x[rf] - x["res_scada"]).mean(), "n_hours": len(x)})
    V = pd.DataFrame(rows)
    V.round(1).to_csv(RESULTS / "43_offset_versions.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n1) Offsets vs SCADA, about {len(J) // 24} forecast days with both versions")
    print(V.round(0).to_string(index=False))

    # ---- 2. night wind & solar gap by wind level
    n = h[np.isin(h.index.hour, NIGHT)]
    g = n.groupby(n.index.normalize())[["res_fc", "res_scada"]].mean()
    g["gap"] = g["res_fc"] - g["res_scada"]
    g["wind_level"] = pd.qcut(g["res_scada"], 5, labels=["Very calm", "Calm", "Medium", "Windy", "Very windy"])
    W = g.groupby("wind_level", observed=True).agg(days=("gap", "size"), scada_res_MW=("res_scada", "mean"),
                                                   forecast_res_MW=("res_fc", "mean"), gap_MW=("gap", "mean"))
    W["gap_pct_of_scada"] = 100 * W["gap_MW"] / W["scada_res_MW"]
    W.round(1).to_csv(RESULTS / "43_offset_wind.csv")
    slope, icpt = np.polyfit(g["res_scada"], g["gap"], 1)
    print("\n2) Night-time wind & solar: forecast minus SCADA, by how windy the night was")
    print(W.round(0).to_string())
    print(f"   gap = {icpt:.0f} MW + {slope:.3f} x SCADA output  (a wind error would grow with wind)")
    print(f"   share of nights with a positive gap: {100 * (g['gap'] > 0).mean():.0f}%")


if __name__ == "__main__":
    main()
