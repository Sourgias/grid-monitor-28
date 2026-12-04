r"""
31_admie_build.py
-----------------
Cleans the ADMIE files downloaded by 30_admie_download.py into ONE hourly table.

What the files look like:
  RealTimeSCADASystemLoad  .xls  sheet 1: block "NET LOAD WITHOUT CRETE (MWh)": a row
                           "Date | 1 .. 25" and one row with the day; hours 1..24 (25 on the
                           October clock change). A second block "CRETE AC CABLES LOAD DEMAND"
                           (Peloponnese -> Crete flow has a minus sign).
  RealTimeSCADARES         .xls  block "REAL TIME RES (MWh)", same layout.
  ISP1DayAheadLoadForecast .xlsx row 2: the date (dd/mm/yyyy), row 3: periods 1..48 (30 min),
  ISP1DayAheadRESForecast        row 4: the values (MW). Careful: there is an EMPTY column in
                                 the middle (a merged cell), so values are read by their
                                 period label, never by position. Usually 2 files per day (_01, _02).

IMPORTANT, "distinguish actual measurements from forecasts":
  The SCADA files measure the TRANSMISSION system: "net load" is the demand seen by the
  high-voltage grid, i.e. AFTER the rooftop / distribution-connected PV is subtracted, and
  "RES" is only the RES connected to the transmission grid.
  The ISP forecasts are for TOTAL load and TOTAL RES (distribution PV included).
  On 2022-07-01 at 13:00 the forecast load was ~2,950 MW above the SCADA load and the forecast
  RES ~2,750 MW above the SCADA RES: the same missing piece, the embedded PV.
  So "SCADA load vs forecast load" is NOT a forecast error. What both sources measure the same
  way is the RESIDUAL load = load - RES (what conventional plants and imports must cover):
      residual_actual   = load_scada - res_scada
      residual_forecast = load_fc    - res_fc
  The script checks this on ALL days and prints the evidence.

Reads  : data\admie\raw\<type>\*.xls / *.xlsx
Writes : data\admie\prepared\admie_hourly.csv.gz  (index = local hour start, Europe/Athens)
         data\admie\prepared\admie_quality.csv
         plots\31_admie_week.png
Requires: pandas, openpyxl, xlrd (for the old .xls files:  pip install xlrd)
"""

import datetime
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------------------------------------------------------- settings
from paths import PROJECT_DIR
RAW = PROJECT_DIR / "data" / "admie" / "raw"
OUT = PROJECT_DIR / "data" / "admie" / "prepared"
PLOTS = PROJECT_DIR / "plots"
TZ = "Europe/Athens"
# The ISP forecast files follow the market day, which is in Central European Time (CET/CEST),
# one hour behind Greece: period 1 = 00:00-00:30 CET = 01:00-01:30 Greek time.
# Evidence: with Greek time the forecast fitted best when shifted by +1 h (MAE 268 vs 383 MW).
# Set to TZ to treat them as Greek time instead.
FORECAST_TZ = "Europe/Berlin"
FORECAST_VERSION = "first"     # "first" = earliest file of the day (_01), "last" = latest correction


# ---------------------------------------------------------------- helpers
def read_sheet(path):
    """First sheet of an .xls / .xlsx as a plain grid (no header)."""
    return pd.read_excel(path, sheet_name=0, header=None)


def hours_in_local_day(day, tz=TZ):
    """23 on the March change, 25 on the October change, else 24."""
    a = pd.Timestamp(day).tz_localize(tz)
    b = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(tz)
    return int((b - a) / pd.Timedelta(hours=1))


def local_steps(day, n, minutes, tz=TZ):
    """n consecutive steps of `minutes` from midnight in `tz`, counted in REAL time, so the
    clock change is handled: returned as Greek-time step starts (tz-aware)."""
    start = pd.Timestamp(day).tz_localize(tz)
    return pd.DatetimeIndex([start + pd.Timedelta(minutes=minutes * k) for k in range(n)]).tz_convert(TZ)


def parse_day(text):
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            return pd.to_datetime(str(text).strip()[:10], format=fmt)
        except ValueError:
            pass
    return pd.to_datetime(text, dayfirst=True, errors="coerce")


TITLES_USED = {}     # which block title was found, per series and day (printed as a check)


def scada_block(grid, title):
    """Find the block whose title contains `title` (or one of several titles, tried in order);
    return (day, values for hours 1..25)."""
    titles = (title,) if isinstance(title, str) else tuple(title)
    r, found = [], None
    for t in titles:
        hit = grid.apply(lambda col: col.astype(str).str.upper().str.contains(t.upper(), regex=False))
        r = np.argwhere(hit.to_numpy())
        if len(r):
            found = t
            break
    if len(r) == 0:
        return None, None
    r0 = r[0][0]
    for r_hdr in range(r0, min(r0 + 6, len(grid))):          # the "Date | 1 2 3 ..." row
        if str(grid.iat[r_hdr, 0]).strip().lower() == "date":
            labels = pd.to_numeric(grid.iloc[r_hdr, 1:], errors="coerce")
            row = grid.iloc[r_hdr + 1]
            day = parse_day(row.iloc[0])
            vals = pd.to_numeric(row.iloc[1:], errors="coerce")
            ok = labels.notna()
            TITLES_USED.setdefault(titles[0], {})[day] = found
            return day, pd.Series(vals[ok].to_numpy(), index=labels[ok].astype(int).to_numpy())
    return None, None


def scada_series(path, title):
    grid = read_sheet(path)
    day, v = scada_block(grid, title)
    if v is None or pd.isna(day):
        return None
    n = hours_in_local_day(day)
    per_hour = steps_per_hour(v.index.max(), n)
    if per_hour == 1:                                         # the usual hourly file (all files up to 2025)
        v = v.reindex(range(1, n + 1))                        # 23 / 24 / 25 hours
        return pd.Series(v.to_numpy(dtype=float), index=local_steps(day, n, 60))
    return to_hourly(v, day, per_hour, TZ)                    # 15-/30-min file -> hourly mean


def forecast_series(path):
    """30-min ISP forecast -> hourly mean (MW = MWh in one hour)."""
    grid = read_sheet(path)
    # Two layouts:
    #   up to Sep 2025: row 2 the date as text "dd/mm/yyyy", row 3 periods 1..48 from column C, row 4 values
    #   from Oct 2025 (15-min market): row 1 periods 1..96 from column E, row 2 "Load Forecast" and the date
    #   as a real date in column D, then the values. So: find the date (text or date cell) and the row
    #   whose numbers start 1, 2, 3, 4, wherever they are.
    day = None
    for r in range(min(6, len(grid))):
        for c in range(grid.shape[1]):
            v = grid.iat[r, c]
            if isinstance(v, (pd.Timestamp, datetime.datetime)) and not pd.isna(v):
                day = pd.Timestamp(v).normalize()
            elif re.match(r"^\d{2}/\d{2}/\d{4}", str(v)):
                day = parse_day(str(v))
            if day is not None:
                break
        if day is not None:
            break
    if day is None:
        raise ValueError("no date found")

    def numbers(row):
        return pd.to_numeric(row.map(lambda v: v if isinstance(v, (int, float, str, np.number)) else np.nan), errors="coerce")

    lab_row = next(r for r in range(len(grid)) if numbers(grid.iloc[r]).dropna().tolist()[:4] == [1, 2, 3, 4])
    labels = numbers(grid.iloc[lab_row])
    vals = numbers(grid.iloc[lab_row + 1])
    ok = labels.notna()                                       # skips the empty merged column / the date cell
    v = pd.Series(vals[ok].to_numpy(dtype=float), index=labels[ok].astype(int).to_numpy()).sort_index()
    per_hour = steps_per_hour(v.index.max(), hours_in_local_day(day, FORECAST_TZ))
    STEPS_SEEN[per_hour] = STEPS_SEEN.get(per_hour, 0) + 1
    return to_hourly(v, day, per_hour, FORECAST_TZ)


STEPS_SEEN = {}      # forecast files per resolution (steps per hour), printed as a check


def steps_per_hour(last_label, hours):
    """1 = hourly, 2 = 30-min, 4 = 15-min. Read from the last period label of the file, because the
    resolution changed: the ISP files were 30-min, and the European markets moved to 15-min
    periods on 1 Oct 2025."""
    ratio = last_label / hours
    return 4 if ratio > 3 else 2 if ratio > 1.5 else 1


def to_hourly(v, day, per_hour, tz):
    """values by period label (1, 2, ...) -> hourly mean in Greek time. Periods are counted in REAL
    time from midnight in `tz`, so the clock changes are handled. Floor in UTC, because in local
    time the repeated October hour is ambiguous."""
    n = per_hour * hours_in_local_day(day, tz)
    v = v.reindex(range(1, n + 1))
    s = pd.Series(v.to_numpy(dtype=float), index=local_steps(day, n, 60 // per_hour, tz))
    hourly = s.groupby(s.index.tz_convert("UTC").floor("h")).mean()
    hourly.index = hourly.index.tz_convert(TZ)
    return hourly


def version_of(path):
    m = re.search(r"_(\d+)\.xlsx?$", path.name)
    return int(m.group(1)) if m else 1


def collect(folder, reader, **kw):
    files = sorted(list(folder.glob("*.xls")) + list(folder.glob("*.xlsx")))
    print(f"  {folder.name}: {len(files)} files")
    parts, bad = [], []
    for f in files:
        try:
            s = reader(f, **kw)
        except Exception as e:
            bad.append((f.name, str(e)[:80]))
            continue
        if s is None or s.empty:
            bad.append((f.name, "no data found"))
            continue
        parts.append(s.rename(version_of(f)))
    print(f"    read {len(parts)}, failed {len(bad)}")
    for b in bad[:3]:
        print("    ! could not read", *b)
    return parts


def combine(parts, which):
    """Several files per day (versions): keep the first or the last version for each hour."""
    if not parts:
        return pd.Series(dtype=float)
    long = pd.concat([p.to_frame("v").assign(version=p.name) for p in parts])
    long = long.dropna(subset=["v"]).reset_index(names="t").sort_values(["t", "version"])
    pick = long.groupby("t").first() if which == "first" else long.groupby("t").last()
    return pick["v"]


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    if any(RAW.glob("*/*.xls")):
        try:
            import xlrd  # noqa: F401  (pandas needs it for the old .xls format)
        except ImportError:
            raise SystemExit("The SCADA files are .xls and need the xlrd package: run  pip install xlrd  "
                             "in the console, restart the kernel, and run again.")
    print("reading ...")
    cols = {
        # ADMIE renamed the blocks on 2021-12-02: before it the load block is "REAL TIME LOAD DEMAND" and the
        # Crete block "CRETA AC CABLES" (and before mid-2021 there is no Crete block at all) -> try both names
        "load_scada": combine(collect(RAW / "RealTimeSCADASystemLoad", scada_series,
                                      title=("NET LOAD", "REAL TIME LOAD DEMAND")), "last"),
        "crete_cable": combine(collect(RAW / "RealTimeSCADASystemLoad", scada_series,
                                       title=("CRETE AC CABLES", "CRETA AC CABLES")), "last"),
        "res_scada": combine(collect(RAW / "RealTimeSCADARES", scada_series, title="REAL TIME RES"), "last"),
        "load_fc": combine(collect(RAW / "ISP1DayAheadLoadForecast", forecast_series), FORECAST_VERSION),
        "res_fc": combine(collect(RAW / "ISP1DayAheadRESForecast", forecast_series), FORECAST_VERSION),
    }
    df = pd.DataFrame(cols).sort_index()
    df.index = pd.DatetimeIndex(df.index).tz_convert(TZ)

    # complete hourly grid in real time (no hour lost or doubled at the clock changes)
    grid = pd.date_range(df.index.min().tz_convert("UTC"), df.index.max().tz_convert("UTC"), freq="h").tz_convert(TZ)
    df = df.reindex(grid)

    # a value of exactly 0 for the whole system is a placeholder, not a measurement
    for c in ("load_scada", "load_fc"):
        df.loc[df[c] <= 0, c] = np.nan
    # a load FORECAST far below the measured load is a wrong file, not a forecast: on 2021-12-20 the
    # "load forecast" file holds a solar-shaped curve (240 MW at night, 2,000 MW at noon) while the real
    # load was 4,700-8,000 MW. Total load forecasts are never below the SCADA load by more than this:
    LOAD_FC_GAP_MAX = 1500    # MW (normally load_fc > load_scada, because of the rooftop PV)
    wrong = (df["load_fc"] - df["load_scada"]) < -LOAD_FC_GAP_MAX
    if wrong.any():
        days = sorted(set(df.index[wrong].tz_localize(None).date.astype(str)))
        print(f"\n! {int(wrong.sum())} hours of load_fc removed as wrong (forecast far below the measured load): {days}")
        df.loc[wrong, "load_fc"] = np.nan

    df["residual_actual"] = df["load_scada"] - df["res_scada"]
    df["residual_fc"] = df["load_fc"] - df["res_fc"]
    df["embedded_pv_est"] = df["load_fc"] - df["load_scada"]       # diagnostic only

    # ------------------------------------------------------------ checks
    print("\n=== block titles found in the SCADA load files (ADMIE renamed them in Dec 2021)")
    for series, per_day in TITLES_USED.items():
        t = pd.Series(per_day).sort_index()
        for name, days in t.groupby(t).groups.items():
            print(f"  {series:<16} '{name}': {len(days)} days, {min(days).date()} -> {max(days).date()}")
    # is the old "REAL TIME LOAD DEMAND" the same quantity as the new "NET LOAD WITHOUT CRETE"?
    # if yes, the forecast-minus-SCADA gap at night (no PV) and the residual-forecast error
    # should not jump at the renaming date.
    night = df[(df.index.hour >= 1) & (df.index.hour <= 4)]
    cont = pd.DataFrame({
        "night gap load_fc - load_scada (MW)": (night["load_fc"] - night["load_scada"]).groupby(night.index.tz_localize(None).to_period("M")).mean(),
        "residual forecast MAE (MW)": (df["residual_fc"] - df["residual_actual"]).abs().groupby(df.index.tz_localize(None).to_period("M")).mean(),
        "mean load_scada (MW)": df["load_scada"].groupby(df.index.tz_localize(None).to_period("M")).mean(),
    })
    print("\n=== continuity across the renaming (2021-12): no jump expected")
    print(cont.loc["2021-06":"2022-06"].round(0).to_string())
    # the same check per month for the new period (2024-26): a jump would mean a
    # change in what ADMIE measures or forecasts (e.g. at the 15-min switch in Oct 2025)
    print("\n=== the same, 2023-07 onwards (no jump expected, also not at 2025-10)")
    print(cont.loc["2023-07":].round(0).to_string())

    print("\n=== forecast files by resolution (steps per hour: 2 = 30-min, 4 = 15-min):", STEPS_SEEN)
    print("\n=== coverage (share of hours with a value)")
    q = pd.DataFrame({"first": df.apply(lambda s: s.first_valid_index()),
                      "last": df.apply(lambda s: s.last_valid_index()),
                      "coverage": df.notna().mean().round(4)})
    print(q.to_string())

    print("\n=== clock-change days (hours in the local day)")
    per_day = df["load_scada"].groupby(df.index.tz_localize(None).normalize()).size()
    print(per_day[per_day != 24].to_string() if (per_day != 24).any() else "  none in the data")

    gap_load = df["load_fc"] - df["load_scada"]
    gap_res = df["res_fc"] - df["res_scada"]
    both = pd.concat([gap_load, gap_res], axis=1).dropna()
    print("\n=== is 'forecast load - SCADA load' just the missing embedded PV?")
    print(f"  correlation with 'forecast RES - SCADA RES': {both.corr().iloc[0, 1]:.2f}  (close to 1 = yes)")
    hr = df.index.hour
    print(f"  mean gap at 12-14h: load {gap_load[(hr >= 12) & (hr < 14)].mean():.0f} MW, "
          f"RES {gap_res[(hr >= 12) & (hr < 14)].mean():.0f} MW")
    print(f"  mean gap at 01-04h: load {gap_load[(hr >= 1) & (hr < 4)].mean():.0f} MW, "
          f"RES {gap_res[(hr >= 1) & (hr < 4)].mean():.0f} MW")

    print("\n=== do forecast and SCADA hours line up? (residual load, error per shift)")
    for k in (-1, 0, 1):
        e = (df["residual_fc"].shift(k) - df["residual_actual"]).abs().mean()
        print(f"  forecast shifted by {k:+d} h: MAE {e:6.0f} MW")
    print("  (the smallest MAE should now be at +0)")

    err = df["residual_fc"] - df["residual_actual"]
    print("\n=== mean (forecast - actual) residual load by hour of day, MW (systematic bias)")
    by_h = err.groupby(df.index.hour).mean().round(0).astype("Int64")
    print("  " + "  ".join(f"{h:02d}:{v}" for h, v in by_h.items()))
    mae = err.abs().mean()
    print(f"\nADMIE day-ahead residual-load forecast: MAE {mae:.0f} MW "
          f"({mae / df['residual_actual'].abs().mean():.1%} of the mean residual load)")

    # ------------------------------------------------------------ save
    out = df.copy()
    out.index = out.index.tz_localize(None)                 # naive local clock time
    out = out.groupby(level=0).mean()                       # October: the repeated hour is averaged
    out.index.name = "timestamp_local"
    out.round(1).to_csv(OUT / "admie_hourly.csv.gz")
    q.to_csv(OUT / "admie_quality.csv")
    print(f"\nsaved {OUT / 'admie_hourly.csv.gz'}: {len(out)} hours, columns {list(out.columns)}")

    # ------------------------------------------------------------ plot: one week
    w0 = out.index[0].normalize() + pd.Timedelta(days=7)
    wk = out.loc[w0: w0 + pd.Timedelta(days=7)]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    wk[["load_fc", "load_scada"]].plot(ax=axes[0], color=["C1", "C0"])
    axes[0].set_title("forecast = TOTAL load, SCADA = load seen by the transmission grid (after rooftop PV)")
    axes[0].set_ylabel("MW")
    wk[["residual_fc", "residual_actual"]].plot(ax=axes[1], color=["C1", "C0"])
    axes[1].set_title("residual load = load - RES: the same quantity in both sources")
    axes[1].set_ylabel("MW")
    fig.tight_layout()
    fig.savefig(PLOTS / "31_admie_week.png", dpi=120)
    print(f"plot: {PLOTS / '31_admie_week.png'}")


if __name__ == "__main__":
    main()
