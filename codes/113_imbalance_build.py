r"""
113_imbalance_build.py  -  ADMIE's weekly settlement files (IMBABE) -> one hourly table on Greek local time
------------------------------------------------------------------------------------------------------------
Needs   : data\imbalance\raw\IMBABE\*.xlsx, downloaded with
            python 30_admie_download.py --types IMBABE --start 2024-04-01 --end 2026-12-09 --out data/imbalance
          and openpyxl
Writes  : data\imbalance\prepared\imbalance_hourly.csv.gz

WHAT IS IN THE FILES  one row per 15 minutes: imbalance price (EUR/MWh), activated balancing energy and, from
  18 July 2025, Curt_Flag. The file does not explain the flag. ADMIE's announcement on article 27.1 par. 2 of the
  Balancing Market Rulebook does, by its date: from 18 July 2025, quarters with curtailment orders are priced as if
  the system had too much power (above +25 MW). So we read the flag as "curtailment orders in this quarter".
CLOCK  The files are on Brussels time (CET/CEST), one hour behind Greece: on the last Sunday of March hour 2 is
  missing (in Greece it would be hour 3). They go through UTC to Greek local time here. The repeated hour of
  October is averaged, as in 31.
VERSIONS  Each week is published two or more times; the latest version is used.

Output columns: imb_price (mean of the 4 quarters), curt (share of the 4 quarters with Curt_Flag = 1, empty
before the flag exists), quarters (how many quarters were found).

Run:  python 113_imbalance_build.py            (about 2 minutes)
"""
import re

import pandas as pd

from paths import PROJECT_DIR

RAW = PROJECT_DIR / "data" / "imbalance" / "raw" / "IMBABE"
OUT = PROJECT_DIR / "data" / "imbalance" / "prepared" / "imbalance_hourly.csv.gz"


def latest_files():
    best = {}
    for f in RAW.glob("*_IMBABE_*.xlsx"):
        m = re.match(r"(\d{8})_IMBABE_(\d+)(?:_(\d+))?\.xlsx$", f.name)
        if m:
            key = (int(m[2]), int(m[3] or 0))
            if m[1] not in best or key > best[m[1]][0]:
                best[m[1]] = (key, f)
    return [best[w][1] for w in sorted(best)]


def read(f):
    d = pd.read_excel(f, sheet_name=0)
    d.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in d.columns]
    price = next(c for c in d.columns if c.startswith("Imbalance Price"))
    t = pd.to_datetime(d["STARTDATE"], errors="coerce")
    out = pd.DataFrame({"t": t, "imb_price": pd.to_numeric(d[price], errors="coerce"),
                        "curt": pd.to_numeric(d["Curt_Flag"], errors="coerce") if "Curt_Flag" in d else float("nan")})
    return out[t.notna()]


def main():
    files = latest_files()
    if not files:
        raise SystemExit(f"No files in {RAW}: run 30 first (see the top of this script).")
    d = pd.concat([read(f) for f in files], ignore_index=True)
    # quarters are in time order inside a file, so the repeated October hour is recognised by its order
    utc = pd.DatetimeIndex(d["t"]).tz_localize("Europe/Brussels", ambiguous="infer")
    d["local"] = utc.tz_convert("Europe/Athens").tz_localize(None).floor("h")
    h = d.groupby("local").agg(imb_price=("imb_price", "mean"), curt=("curt", "mean"), quarters=("imb_price", "count"))
    h.index.name = "timestamp_local"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    h.round(4).to_csv(OUT, compression="gzip")
    print(f"{len(files)} weeks, {len(h)} hours, {h.index.min()} -> {h.index.max()}; "
          f"hours without 4 quarters: {int((h.quarters != 4).sum())}; Curt_Flag from {h.curt.first_valid_index()}")
    print(h["imb_price"].describe().round(1).to_string())
    # the clock: the imbalance price must follow the day-ahead price best at shift 0
    p = pd.read_csv(PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz")
    p = p.set_index(pd.to_datetime(p["date"]) + pd.to_timedelta(p["hour"], unit="h"))["price"]
    p = p[~p.index.duplicated()]
    c = {s: h["imb_price"].corr(p.reindex(h.index + pd.Timedelta(hours=s)).set_axis(h.index)) for s in (-2, -1, 0, 1, 2)}
    print("clock check, correlation with the day-ahead price by shift in hours:", {k: round(v, 3) for k, v in c.items()})
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
