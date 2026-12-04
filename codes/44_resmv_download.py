r"""
44_resmv_download.py  -  download ADMIE's medium-voltage (distribution) RES injection files
--------------------
Produces: data\admie\raw\RESMV\*.xlsx      (one file per day, latest version kept)
          data\admie\resmv_download_log.csv

Why: the ADMIE file list has a separate daily type "RESMV" ("Actual RES MV Injections",
non-certified, published the next morning) and a monthly "certified MV, LV RES Injections".
If the night-time gap between ADMIE's RES forecast and the SCADA "RES Injections" file
(~234 MW, script 43) is distribution-connected generation, the MV file should show about
that much at night. This script only downloads; the comparison comes next, once we know
the file layout.
"""

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from paths import PROJECT_DIR

START, END = "2021-01-01", "2026-10-31"   # from 2021: 46 needs training history; to 2026 for 51
CATEGORY = "RESMV"
API = "https://www.admie.gr/getOperationMarketFilewRange?dateStart={a}&dateEnd={b}&FileCategory={c}"
OUT = PROJECT_DIR / "data" / "admie" / "raw" / CATEGORY
LOG = PROJECT_DIR / "data" / "admie" / "resmv_download_log.csv"


def list_files(a, b):
    with urllib.request.urlopen(API.format(a=a, b=b, c=CATEGORY), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in pd.date_range(START, END, freq="MS"):
        a, b = m.strftime("%Y-%m-%d"), (m + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
        try:
            items = list_files(a, b)
        except Exception as e:
            print(f"  ! {a}: {e}")
            continue
        # several versions per day (_01.._04): keep the latest published one per covered day
        best = {}
        for it in items:
            day = it.get("file_fromdate")
            if day not in best or it.get("file_published", "") > best[day].get("file_published", ""):
                best[day] = it
        for day, it in sorted(best.items()):
            url = it["file_path"].replace("\\/", "/")
            name = Path(url).name
            path = OUT / name
            status = "exists"
            if not path.exists():
                try:
                    urllib.request.urlretrieve(url, path)
                    status = "downloaded"
                    time.sleep(0.3)
                except Exception as e:
                    status = f"error: {e}"
            rows.append({"day": day, "file": name, "published": it.get("file_published"), "status": status})
        print(f"  {m:%Y-%m}: {len(best)} days")
    pd.DataFrame(rows).to_csv(LOG, index=False)
    print(f"\nSaved {sum(r['status'] == 'downloaded' for r in rows)} new files to {OUT}")


if __name__ == "__main__":
    main()
