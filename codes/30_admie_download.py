r"""
30_admie_download.py
--------------------
Downloads ADMIE (IPTO) operation & market files, using ADMIE's
public File Download API:
    https://www.admie.gr/en/market/market-statistics/file-download-api

Step 1 (always): asks ADMIE for the list of file types, saves it, and prints the ones
        about load, RES and forecasts, so we can check the exact names.
Step 2: for every type in CATEGORIES, asks month by month which files cover the period
        and downloads them to data\admie\raw\<type>\ (files already there are skipped).

Run it once with DOWNLOAD = False, look at the printed types, fix CATEGORIES if a name
is different, then run again with DOWNLOAD = True.

Period and folder can be changed on the command line, e.g. the extra months of 2020 used
only for the renewables-share chart (kept in their own folder, so 31 never reads them):
    python 30_admie_download.py --start 2020-11-01 --end 2021-01-01 --out data/admie_2020

Writes : data\admie\filetypes.json, data\admie\raw\<type>\*.xls(x), data\admie\download_log.csv
Requires: only the Python standard library (+ pandas for the log)
"""

import argparse
import difflib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- settings
from paths import PROJECT_DIR
OUT_DIR = PROJECT_DIR / "data" / "admie"
START, END = "2021-01-01", "2026-11-01"     # END is not included. Files that already exist are skipped,
                                            # so a second run downloads only what is missing
DOWNLOAD = True                            # False = only list the file types (step 1)

# What we need. RealTimeSCADASystemLoad is confirmed on ADMIE's API page;
# the other names are our best guess -> check them against the printed list (step 1).
CATEGORIES = {
    "RealTimeSCADASystemLoad": "actual system load (measurement)",
    "RealTimeSCADARES": "actual RES generation (measurement)",
    "ISP1DayAheadLoadForecast": "ADMIE day-ahead load forecast (forecast)",
    "ISP1DayAheadRESForecast": "ADMIE day-ahead RES forecast (forecast)",
    # later ADMIE runs
    "ISP2DayAheadLoadForecast": "ADMIE 2nd ISP run, load (forecast)",
    "ISP2DayAheadRESForecast": "ADMIE 2nd ISP run, RES (forecast)",
    "ISP3IntraDayLoadForecast": "ADMIE intraday ISP run, load (forecast)",
    "ISP3IntraDayRESForecast": "ADMIE intraday ISP run, RES (forecast)",
}
# a later start for the new types: we only need a recent year or two of them (saves hours of downloading)
CATEGORY_START = {c: "2025-01-01" for c in CATEGORIES if c.startswith(("ISP2", "ISP3"))}
KEYWORDS = ["load", "res", "scada", "forecast", "φορτ", "απε", "πρόβλ"]   # for the printed list

BASE = "https://www.admie.gr"
HEADERS = {"User-Agent": "Mozilla/5.0 (student research script)"}
PAUSE_S = 0.5                               # be polite to the server


# ---------------------------------------------------------------- helpers
def get(url, binary=False, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            return data if binary else json.loads(data.decode("utf-8"))
        except Exception as e:                      # network hiccup -> retry
            if k == tries - 1:
                raise
            print(f"    retry ({e})")
            time.sleep(2 * (k + 1))


def find_file_urls(obj):
    """ADMIE's JSON field names are not documented, so: collect every string that looks
    like a link to a file (xls, xlsx, zip, csv), wherever it is in the response."""
    found = []
    if isinstance(obj, dict):
        for v in obj.values():
            found += find_file_urls(v)
    elif isinstance(obj, list):
        for v in obj:
            found += find_file_urls(v)
    elif isinstance(obj, str):
        s = obj.strip()
        if s.lower().split("?")[0].endswith((".xls", ".xlsx", ".zip", ".csv")):
            found.append(s if s.startswith("http") else urllib.parse.urljoin(BASE + "/", s))
    return found


def published_times(obj, out=None):
    """{file url: publication time} for every dict in the answer that holds a file link and a
    'published'-like field (ADMIE calls it file_published). Needed to know WHEN a forecast was known."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        urls = find_file_urls({k: v for k, v in obj.items() if isinstance(v, str)})
        pub = next((v for k, v in obj.items() if "publish" in k.lower() and isinstance(v, str)), None)
        for u in urls:
            out[u] = pub
        for v in obj.values():
            if isinstance(v, (dict, list)):
                published_times(v, out)
    elif isinstance(obj, list):
        for v in obj:
            published_times(v, out)
    return out


def month_ranges(start, end):
    edges = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end), freq="MS")
    edges = edges.insert(0, pd.Timestamp(start)) if edges[0] != pd.Timestamp(start) else edges
    edges = edges.append(pd.DatetimeIndex([pd.Timestamp(end)]))
    for a, b in zip(edges[:-1], edges[1:]):
        if a < b:
            yield a.strftime("%Y-%m-%d"), (b - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def names_in(filetypes_json):
    """All strings in the file-type list (codes and descriptions)."""
    out = []
    if isinstance(filetypes_json, dict):
        for v in filetypes_json.values():
            out += names_in(v)
    elif isinstance(filetypes_json, list):
        for v in filetypes_json:
            out += names_in(v)
    elif isinstance(filetypes_json, str):
        out.append(filetypes_json)
    return out


# ---------------------------------------------------------------- step 1: file types
def list_filetypes():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ft = get(f"{BASE}/getFiletypeInfoEN")
    (OUT_DIR / "filetypes.json").write_text(json.dumps(ft, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved the full list: {OUT_DIR / 'filetypes.json'}")

    entries = ft if isinstance(ft, list) else next((v for v in ft.values() if isinstance(v, list)), [ft])
    print("\nfile types about load / RES / forecasts:")
    for e in entries:
        text = json.dumps(e, ensure_ascii=False)
        if any(k in text.lower() for k in KEYWORDS):
            print("  ", text[:200])

    all_names = set(names_in(ft))
    print("\nour CATEGORIES:")
    for c in CATEGORIES:
        if c in all_names:
            print(f"   OK       {c}")
        else:
            close = difflib.get_close_matches(c, all_names, n=3, cutoff=0.5)
            print(f"   MISSING  {c}   -> closest names: {close}")
    return all_names


# ---------------------------------------------------------------- step 2: download
def download(valid_names):
    log = []
    for cat, what in CATEGORIES.items():
        if valid_names and cat not in valid_names:
            print(f"\nskip {cat}: not in ADMIE's file types (fix the name in CATEGORIES)")
            continue
        folder = OUT_DIR / "raw" / cat
        folder.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {cat}  ({what})")
        seen = set()
        for a, b in month_ranges(CATEGORY_START.get(cat, START), END):
            q = urllib.parse.urlencode({"dateStart": a, "dateEnd": b, "FileCategory": cat})
            try:
                resp = get(f"{BASE}/getOperationMarketFilewRange?{q}")
            except Exception as e:
                print(f"  {a}..{b}: listing failed ({e})")
                continue
            urls = [u for u in find_file_urls(resp) if u not in seen]
            pub = published_times(resp)
            seen.update(urls)
            new = 0
            for u in urls:
                name = urllib.parse.unquote(Path(urllib.parse.urlparse(u).path).name)
                target = folder / name
                status = "exists"
                if not target.exists():
                    try:
                        target.write_bytes(get(u, binary=True))
                        status, new = "downloaded", new + 1
                    except Exception as e:
                        status = f"failed: {e}"
                    time.sleep(PAUSE_S)
                log.append({"category": cat, "month": a[:7], "file": name, "url": u,
                            "published": pub.get(u), "status": status})
            print(f"  {a[:7]}: {len(urls):3d} files listed, {new:3d} new")
            if not urls and isinstance(resp, (dict, list)) and a == CATEGORY_START.get(cat, START):
                print("    (no file links found; first part of the answer:)",
                      json.dumps(resp, ensure_ascii=False)[:300])
    # one log per run would forget older runs -> keep the old rows of other types / months too
    new = pd.DataFrame(log)
    path = OUT_DIR / "download_log.csv"
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old, new]).drop_duplicates(subset=["category", "file"], keep="last")
    new.to_csv(path, index=False)
    print(f"\nlog: {OUT_DIR / 'download_log.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download ADMIE files through the File Download API.")
    ap.add_argument("--start", default=START, help=f"first day, YYYY-MM-DD (default {START})")
    ap.add_argument("--end", default=END, help=f"day after the last one, YYYY-MM-DD (default {END})")
    ap.add_argument("--out", default=None, help="output folder, relative to the project (default data/admie)")
    ap.add_argument("--types", default=None,
                    help="comma-separated ADMIE file types to download instead of CATEGORIES "
                         "(names as in filetypes.json), e.g. DailyAuctionsSpecificationsATC,ISP1Requirements")
    args = ap.parse_args()
    START, END = args.start, args.end
    if args.types:
        CATEGORIES = {t.strip(): "requested on the command line" for t in args.types.split(",") if t.strip()}
        CATEGORY_START = {}
    if args.out:
        OUT_DIR = PROJECT_DIR / args.out
    names = list_filetypes()
    if DOWNLOAD:
        download(names)
    else:
        print("\nDOWNLOAD = False -> only listed the file types. Check the names, then set DOWNLOAD = True.")
