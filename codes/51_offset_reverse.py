r"""
51_offset_reverse.py  -  reverse-engineer ADMIE's net-load offset
-------------------------------------------------------------------------------
Needs   : data\admie\raw\RESMV\*.xlsx             (44, run with END = 2026-10-31)
          data\admie\prepared\admie_hourly.csv.gz (31)
Writes  : results\51_night_daily.csv     one row per day, night hours 00-04
          results\51_quarterly.csv       the same per quarter, with installed MV capacity
          results\51_regression.csv      which parts of the gaps the MV generation explains
          results\51_by_wind.csv         leftover gap by how windy ADMIE expected the night to be
          plots\51_offset_parts.png

THE QUESTION
  At night (no sun) ADMIE's forecast is above the grid meters on both sides:
      load gap = load forecast - SCADA load          (~120 MW in 2022-23)
      RES gap  = RES forecast  - SCADA RES           (~240 MW)
  net-load offset = load gap - RES gap               (~ -120 MW: forecast below the meters)
  Generation on the distribution network (RESMV: small wind, small hydro, CHP) is invisible to
  SCADA on BOTH sides, so it adds to both gaps and cancels in net load. What creates the net-load
  offset is what is left after removing it:
      load leftover = load gap - MV generation
      RES leftover  = RES gap  - MV generation
      net offset    = load leftover - RES leftover
  A candidate for the RES leftover is generation that has no column in RESMV, e.g. biomass and
  biogas plants (~100-130 MW installed in 2022-23, running day and night). But it creates a
  net-load offset ONLY if it is counted in ADMIE's RES forecast and NOT in its demand forecast.

THE TESTS (each prints what to look for)
  A. Profile across the night hours: flat = a plant running constantly; changing = something else.
  B. Regression per day: RES gap = a + b_wind*MV wind + b_hydro*MV hydro + b_chp*MV CHP.
     b's near 1 = those files explain their part exactly; a = the constant left over.
     The same for the load gap. A large a on the RES side and a small a on the load side = the
     leftover is counted on one side only.
  C. Does the RES leftover grow on windy nights? (it would, if it were a wind-forecast error)
  D. Quarter by quarter 2021-2026: does the leftover stay steady, or grow with installed capacity?
"""

import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from paths import PROJECT_DIR, ADMIE_HOURLY

RAW = PROJECT_DIR / "data" / "admie" / "raw" / "RESMV"
HOURLY = ADMIE_HOURLY
RESULTS = PROJECT_DIR / "results"
PLOTS = PROJECT_DIR / "plots"
NIGHT = [0, 1, 2, 3, 4]
N_BOOT = 1000
SHOW_PLOTS = True
NAMES = ["wind", "hydro", "chp", "pv"]


def read_one(f):
    """one RESMV file -> hourly MW per type (+ installed MW). Columns (checked in 45): day, period,
    then energy (kWh) and installed capacity (MW) for wind, small hydro, CHP and PV. Periods are
    hours (1..24, hour ending); if a file has more than 25 periods it is read as 15-minute."""
    x = pd.read_excel(f, header=0)
    if x.shape[1] < 10:
        return None
    x = x.iloc[:, :10]
    x.columns = ["day", "period"] + [f"{n}_{k}" for n in NAMES for k in ("kwh", "cap")]
    x = x[pd.to_numeric(x["period"], errors="coerce").notna()].copy()
    if x.empty:
        return None
    p = x["period"].astype(int)
    per_hour = 4 if p.max() > 25 else 1
    x["ts"] = pd.to_datetime(x["day"].astype(int).astype(str)) + pd.to_timedelta((p - 1) * 60 // per_hour, unit="m")
    for n in NAMES:
        x[n] = pd.to_numeric(x[f"{n}_kwh"], errors="coerce") / 1000 * per_hour   # energy in a period -> MW
        x[f"{n}_cap"] = pd.to_numeric(x[f"{n}_cap"], errors="coerce")
    keep = NAMES + [f"{n}_cap" for n in NAMES]
    return x.set_index("ts")[keep].resample("h").mean()


def read_mv():
    frames = []
    files = sorted(glob.glob(str(RAW / "*.xlsx")))
    for f in files:
        try:
            r = read_one(f)
        except Exception as e:
            print(f"  ! could not read {f[-30:]}: {e}")
            continue
        if r is not None:
            frames.append(r)
    M = pd.concat(frames)
    M = M[~M.index.duplicated(keep="last")].sort_index()
    daily = M[NAMES].sum(axis=1).groupby(M.index.normalize()).sum()
    empty = daily[daily < 100].index
    M = M[~M.index.normalize().isin(empty)]
    print(f"RESMV: {len(files)} files, {M.index.normalize().nunique()} usable days "
          f"({M.index.min().date()} -> {M.index.max().date()}), {len(empty)} empty days skipped")
    M["mv_nonpv"] = M["wind"] + M["hydro"] + M["chp"]
    return M


def ols(y, X):
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def boot_ols(y, X, rng):
    coef = ols(y, X)
    n = len(y)
    B = np.array([ols(y[i], X[i]) for i in (rng.integers(0, n, n) for _ in range(N_BOOT))])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return coef, lo, hi


def main():
    RESULTS.mkdir(exist_ok=True)
    PLOTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    M = read_mv()
    h = pd.read_csv(HOURLY, index_col=0)
    h.index = pd.to_datetime(h.index.astype(str).str[:19])
    h = h[~h.index.duplicated()]
    J = M.join(h, how="inner")
    J["load_gap"] = J["load_fc"] - J["load_scada"]
    J["res_gap"] = J["res_fc"] - J["res_scada"]
    J["net_offset"] = J["residual_fc"] - J["residual_actual"]
    n = J[np.isin(J.index.hour, NIGHT)].dropna(subset=["load_gap", "res_gap", "mv_nonpv"])

    # ---------------- per day (night means)
    cols = ["wind", "hydro", "chp", "mv_nonpv", "load_gap", "res_gap", "net_offset", "res_fc",
            "wind_cap", "hydro_cap", "chp_cap", "pv_cap"]
    d = n.groupby(n.index.normalize())[cols].mean()
    d["load_left"] = d["load_gap"] - d["mv_nonpv"]
    d["res_left"] = d["res_gap"] - d["mv_nonpv"]
    d.round(1).to_csv(RESULTS / "51_night_daily.csv")
    pd.set_option("display.width", 220)
    print(f"\n{len(d)} nights with both RESMV and ADMIE data. Night 00-04h means, MW:")
    print(d[["mv_nonpv", "load_gap", "res_gap", "load_left", "res_left", "net_offset"]].mean().round(0).to_string())
    print("  check: net_offset ~ load_left - res_left")

    # ---------------- A. profile across the night hours
    n2 = n.assign(res_left=n["res_gap"] - n["mv_nonpv"], load_left=n["load_gap"] - n["mv_nonpv"])
    prof = n2.groupby(n2.index.hour)[["mv_nonpv", "res_left", "load_left"]].mean()
    print("\nA. Leftovers by night hour (flat = something constant):")
    print(prof.round(0).to_string())

    # ---------------- B. regression per day
    X = d[["wind", "hydro", "chp"]].to_numpy()
    rows = []
    for side in ("res_gap", "load_gap"):
        coef, lo, hi = boot_ols(d[side].to_numpy(), X, rng)
        for i, nm in enumerate(["constant (MW)", "x MV wind", "x MV small hydro", "x MV CHP"]):
            rows.append({"gap": side, "term": nm, "estimate": coef[i], "ci_lo": lo[i], "ci_hi": hi[i]})
    R = pd.DataFrame(rows)
    R.round(2).to_csv(RESULTS / "51_regression.csv", index=False)
    print("\nB. Gap = constant + b * each MV type (night, per day), 95% bootstrap intervals:")
    print(R.round(2).to_string(index=False))
    print("  b near 1 = that file explains its part one-for-one. Compare the two constants:\n"
          "  a constant on the RES side much larger than on the load side = something counted in the\n"
          "  RES forecast only. That one-sided part is what makes the net-load offset.")

    # ---------------- C. wind dependence
    d["windy"] = pd.qcut(d["res_fc"], 5, labels=["calmest", "calm", "middle", "windy", "windiest"])
    W = d.groupby("windy", observed=True)[["res_fc", "mv_nonpv", "res_left", "load_left", "net_offset"]].mean()
    W.round(0).to_csv(RESULTS / "51_by_wind.csv")
    print("\nC. By how windy ADMIE expected the night to be (ADMIE's night RES forecast, fifths of days):")
    print(W.round(0).to_string())
    print("  res_left growing with wind = a wind-forecast error; flat = something that ignores the wind.")

    # ---------------- D. quarter by quarter
    q = d.groupby(d.index.to_period("Q"))[["mv_nonpv", "load_left", "res_left", "net_offset",
                                           "wind_cap", "hydro_cap", "chp_cap"]].mean()
    q["nights"] = d.groupby(d.index.to_period("Q")).size()
    q.round(0).to_csv(RESULTS / "51_quarterly.csv")
    print("\nD. Quarter by quarter (night means, MW; *_cap = installed MV capacity from the files):")
    print(q.round(0).to_string())
    print("  For comparison, reported biomass+biogas capacity in Greece: ~102 MW (mid-2022), ~131 MW (mid-2023)\n"
          "  (DAPEEP via Balkan Green Energy News). A leftover that grows like that fits; a flat one does not.")

    # ---------------- plot
    fig, ax = plt.subplots(figsize=(11, 4))
    t = q.index.to_timestamp()
    ax.plot(t, q["mv_nonpv"], marker="o", label="MV generation (RESMV, no PV)")
    ax.plot(t, q["res_left"], marker="o", label="RES gap left after MV")
    ax.plot(t, q["load_left"], marker="o", label="load gap left after MV")
    ax.plot(t, -q["net_offset"], marker="o", ls="--", color="black", label="net-load offset (meters - forecast)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("MW, night 00-04h")
    ax.set_title("Where ADMIE's night-time offset comes from, quarter by quarter")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "51_offset_parts.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print("\nSaved results\\51_*.csv and plots\\51_offset_parts.png")


if __name__ == "__main__":
    main()
