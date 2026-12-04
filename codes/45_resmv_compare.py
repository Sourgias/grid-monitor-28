r"""
45_resmv_compare.py  -  does distribution-connected RES explain ADMIE's offset?
-------------------
Needs:    data\admie\raw\RESMV\*.xlsx   (44_resmv_download.py)
          data\admie\prepared\admie_hourly.csv.gz
Produces: results\45_resmv_night.csv    night-time (00-05h) averages per day
          results\45_resmv_summary.csv  one-line summary + per season

RESMV file layout (checked): one sheet, columns ΗΜΕΡΑ (yyyymmdd), ΩΡΑ (1..24, hour ending),
then energy (kWh) and installed capacity (MW) for Β/Α (wind), ΜΥΗΣ (small hydro),
ΣΗΘΥΑ (CHP) and Φ/Β (PV) connected to the medium-voltage (distribution) network.
Some files are empty (all zeros) and are skipped.

Idea: generation on the distribution network appears in ADMIE's forecasts but not in the
SCADA files, both on the RES side and on the demand side (the demand it covers never reaches
the high-voltage grid). If so, at night:
   load forecast - SCADA load   ~ MV RES      (demand side)
   RES forecast  - SCADA RES    ~ MV RES      (supply side)
and the two cancel in net load. Whatever RES gap is left over is what creates the net-load offset.
"""

import glob

import numpy as np
import pandas as pd

from paths import PROJECT_DIR, ADMIE_HOURLY

RAW = PROJECT_DIR / "data" / "admie" / "raw" / "RESMV"
HOURLY = ADMIE_HOURLY
RESULTS = PROJECT_DIR / "results"
NIGHT = [0, 1, 2, 3, 4]
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
COLS = ["day", "hour", "wind_kwh", "wind_cap", "hydro_kwh", "hydro_cap",
        "chp_kwh", "chp_cap", "pv_kwh", "pv_cap"]


def read_mv():
    frames = []
    for f in sorted(glob.glob(str(RAW / "*.xlsx"))):
        x = pd.read_excel(f, header=0)
        if x.shape[1] < 10:
            continue
        x = x.iloc[:, :10]
        x.columns = COLS
        x = x[pd.to_numeric(x["hour"], errors="coerce").notna()]
        x["ts"] = pd.to_datetime(x["day"].astype(int).astype(str)) + \
            pd.to_timedelta(x["hour"].astype(int) - 1, unit="h")     # hour ending -> hour start
        frames.append(x)
    M = pd.concat(frames).drop_duplicates("ts").set_index("ts").sort_index()
    for c in ["wind", "hydro", "chp", "pv"]:
        M[c] = pd.to_numeric(M[f"{c}_kwh"], errors="coerce") / 1000   # kWh in one hour -> MW
    M["mv_nonpv"] = M["wind"] + M["hydro"] + M["chp"]
    daily = M[["wind", "hydro", "chp", "pv"]].sum(axis=1).groupby(M.index.normalize()).sum()
    empty = daily[daily < 100].index                                   # broken / all-zero files
    if len(empty):
        print(f"  skipped {len(empty)} empty day(s): {', '.join(str(d.date()) for d in empty)}")
    return M[~M.index.normalize().isin(empty)]


def main():
    RESULTS.mkdir(exist_ok=True)
    M = read_mv()
    h = pd.read_csv(HOURLY, index_col=0, parse_dates=True)
    h = h[~h.index.duplicated()]
    J = M.join(h, how="inner")
    J["res_gap"] = J["res_fc"] - J["res_scada"]
    J["load_gap"] = J["load_fc"] - J["load_scada"]
    J["net_offset"] = J["residual_fc"] - J["residual_actual"]
    n = J[np.isin(J.index.hour, NIGHT)]
    d = n.groupby(n.index.normalize())[["wind", "hydro", "chp", "mv_nonpv",
                                        "load_gap", "res_gap", "net_offset"]].mean()
    d["res_gap_minus_mv"] = d["res_gap"] - d["mv_nonpv"]
    d["season"] = d.index.month.map(SEASON)
    d.round(1).to_csv(RESULTS / "45_resmv_night.csv")

    allrow = d.drop(columns="season").mean().to_frame().T.assign(group="All days", days=len(d))
    seas = d.groupby("season").mean(numeric_only=True).assign(days=d.groupby("season").size())
    seas = seas.reindex(["Winter", "Spring", "Summer", "Autumn"]).reset_index().rename(columns={"season": "group"})
    S = pd.concat([allrow, seas], ignore_index=True)
    cols = ["group", "days", "wind", "hydro", "chp", "mv_nonpv", "load_gap", "res_gap",
            "res_gap_minus_mv", "net_offset"]
    S[cols].round(1).to_csv(RESULTS / "45_resmv_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"Night-time (00-05h) averages, MW, {len(d)} days:")
    print(S[cols].round(0).to_string(index=False))
    print(f"\n  corr(load gap, MV RES) across days: {d['load_gap'].corr(d['mv_nonpv']):.2f}")
    print(f"  corr(RES gap,  MV RES) across days: {d['res_gap'].corr(d['mv_nonpv']):.2f}")


if __name__ == "__main__":
    main()
