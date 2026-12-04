r"""
39_entsoe_check.py  -  do the ENTSO-E numbers for Greece agree with the ADMIE files we use?
------------------
Needs:    an ENTSO-E Transparency Platform API token (free, see below)
          data\admie\prepared\admie_hourly.csv.gz   (31)
Produces: data\entsoe\raw\<what>_<YYYYMM>.xml       downloaded answers (kept, skipped next time)
          data\entsoe\prepared\entsoe_hourly.csv.gz  hourly, Greek local time
          results\39_entsoe_vs_admie.csv             agreement per quantity
          plots\39_entsoe_vs_admie.png

Why: the presentation names "IPTO and ENTSO-E" as data sources. ADMIE (IPTO) is the original
source; ENTSO-E republishes what each operator sends. This script checks that the two agree,
so the report can say why we work with ADMIE's files (they also hold the ISP forecast versions
and publication times that ENTSO-E does not).

Token (one-time):
  1. Register at https://transparency.entsoe.eu (free).
  2. E-mail transparency@entsoe.eu with subject "Restful API access" and your account e-mail;
     they enable it (can take a few days).
  3. In My Account Settings -> "Generate a new token".
  4. Put the token in the environment variable ENTSOE_TOKEN, or in a one-line file
     codes\entsoe_token.txt (never share or commit that file).

Compared quantities (ENTSO-E codes):
  - Actual total load              A65 / A16   vs ADMIE load_scada
  - Day-ahead total load forecast  A65 / A01   vs ADMIE load_fc   (ISP1 _01)
  - Actual wind + solar generation A75 / A16 (B16 solar, B19 wind onshore, B18 offshore)
                                               vs ADMIE res_scada
ENTSO-E times are UTC; they are converted to Europe/Athens and averaged to hours,
like 31 does for ADMIE.
"""

import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd
import matplotlib.pyplot as plt

from paths import PROJECT_DIR, ADMIE_HOURLY

# ------------------------------------------------------------------ settings
START, END = "2022-07-01", "2023-10-01"     # same period as the walk-forward test
DOMAIN = "10YGR-HTSO-----Y"                # Greece (IPTO control area / bidding zone)
URL = "https://web-api.tp.entsoe.eu/api"
RAW = PROJECT_DIR / "data" / "entsoe" / "raw"
PREP = PROJECT_DIR / "data" / "entsoe" / "prepared"
ADMIE_FILE = ADMIE_HOURLY
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"
TZ = "Europe/Athens"
SHOW_PLOTS = True

QUERIES = {   # name -> request parameters (besides token and period)
    "load_actual": {"documentType": "A65", "processType": "A16", "outBiddingZone_Domain": DOMAIN},
    "load_dayahead": {"documentType": "A65", "processType": "A01", "outBiddingZone_Domain": DOMAIN},
    "generation": {"documentType": "A75", "processType": "A16", "in_Domain": DOMAIN},
}
RES_PSR = {"B16": "solar", "B18": "wind_offshore", "B19": "wind_onshore"}
PAIRS = [   # (label, ENTSO-E column, ADMIE column)
    ("Actual load", "load_actual", "load_scada"),
    ("Day-ahead load forecast", "load_dayahead", "load_fc"),
    ("Actual wind + solar", "res_actual", "res_scada"),
]


# ------------------------------------------------------------------ download
def token():
    t = os.environ.get("ENTSOE_TOKEN", "").strip()
    f = PROJECT_DIR / "codes" / "entsoe_token.txt"
    if not t and f.exists():
        t = f.read_text(encoding="utf-8").strip()
    if not t:
        raise SystemExit("No ENTSO-E token: set ENTSOE_TOKEN or create codes\\entsoe_token.txt "
                         "(see the top of this file).")
    return t


def months():
    s = pd.date_range(START, END, freq="MS", tz="UTC")
    return list(zip(s[:-1], s[1:]))


def download(tok):
    RAW.mkdir(parents=True, exist_ok=True)
    for name, params in QUERIES.items():
        for a, b in months():
            path = RAW / f"{name}_{a:%Y%m}.xml"
            if path.exists() and path.stat().st_size > 0:
                continue
            q = dict(params, securityToken=tok,
                     periodStart=a.strftime("%Y%m%d%H%M"), periodEnd=b.strftime("%Y%m%d%H%M"))
            req = f"{URL}?{urllib.parse.urlencode(q)}"
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        path.write_bytes(r.read())
                    print(f"  {path.name} downloaded")
                    break
                except Exception as e:           # 429 / timeouts: wait and retry
                    print(f"  {path.name}: {e} (retry {attempt + 1}/3)")
                    time.sleep(10)
            time.sleep(1)                         # be polite: the API allows ~400 requests/min


# ------------------------------------------------------------------ parse
def _tag(e):
    return e.tag.split("}")[-1]


def _find(e, name):
    for c in e.iter():
        if _tag(c) == name:
            return c
    return None


def parse(path):
    """One ENTSO-E XML answer -> DataFrame [time_utc, value, psr, direction]."""
    root = ET.parse(path).getroot()
    if _tag(root) == "Acknowledgement_MarketDocument":       # error / no data
        reason = _find(root, "text")
        print(f"  ! {path.name}: {reason.text if reason is not None else 'no data'}")
        return pd.DataFrame(columns=["time_utc", "value", "psr", "direction"])
    rows = []
    for ts in (c for c in root if _tag(c) == "TimeSeries"):
        psr = _find(ts, "psrType")
        psr = psr.text if psr is not None else ""
        direction = "out" if _find(ts, "outBiddingZone_Domain.mRID") is not None else "in"
        for per in (c for c in ts if _tag(c) == "Period"):
            start = pd.Timestamp(_find(_find(per, "timeInterval"), "start").text)
            res = _find(per, "resolution").text                  # PT15M / PT30M / PT60M
            step = pd.Timedelta(minutes=int(res[2:-1])) if res.endswith("M") else pd.Timedelta(hours=1)
            pts = sorted(((int(_find(p, "position").text), float(_find(p, "quantity").text))
                          for p in per if _tag(p) == "Point"))
            # ENTSO-E may skip repeated values ("curve type A03"): fill forward to the next position
            for i, (pos, val) in enumerate(pts):
                nxt = pts[i + 1][0] if i + 1 < len(pts) else pos + 1
                for k in range(pos, nxt):
                    rows.append((start + (k - 1) * step, val, psr, direction))
    df = pd.DataFrame(rows, columns=["time_utc", "value", "psr", "direction"])
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    return df


def to_local_hourly(s):
    """UTC series at any resolution -> hourly mean on Greek local clock time (as in 31)."""
    h = s.groupby(s.index.floor("h")).mean()
    h.index = h.index.tz_convert(TZ)
    loc = h.groupby(h.index.tz_localize(None)).mean()      # October: repeated hour averaged
    return loc


def build():
    out = {}
    for name in QUERIES:
        files = sorted(RAW.glob(f"{name}_*.xml"))
        df = pd.concat([parse(f) for f in files], ignore_index=True) if files else pd.DataFrame()
        if df.empty:
            print(f"  ! no data for {name}")
            continue
        if name == "generation":
            g = df[(df["direction"] == "in") & df["psr"].isin(RES_PSR)]
            for psr, col in RES_PSR.items():
                part = g[g["psr"] == psr].groupby("time_utc")["value"].mean()
                if len(part):
                    out[col] = to_local_hourly(part)
        else:
            out[name] = to_local_hourly(df.groupby("time_utc")["value"].mean())
    E = pd.DataFrame(out)
    res_cols = [c for c in RES_PSR.values() if c in E]
    if res_cols:
        E["res_actual"] = E[res_cols].sum(axis=1, min_count=1)
    PREP.mkdir(parents=True, exist_ok=True)
    E.index.name = "timestamp_local"
    E.round(1).to_csv(PREP / "entsoe_hourly.csv.gz")
    return E


# ------------------------------------------------------------------ compare
def compare(E):
    A = pd.read_csv(ADMIE_FILE, index_col=0, parse_dates=True)
    A = A[~A.index.duplicated()]
    J = E.join(A, how="inner")
    J = J[(J.index >= START) & (J.index < END)]
    rows = []
    for label, e, a in PAIRS:
        if e not in J or a not in J:
            continue
        d = J[[e, a]].dropna()
        diff = d[e] - d[a]
        night = diff[(diff.index.hour <= 5) | (diff.index.hour >= 22)]
        noon = diff[(diff.index.hour >= 11) & (diff.index.hour <= 15)]
        rows.append({"quantity": label, "hours": len(d), "corr": d[e].corr(d[a]),
                     "mean_ENTSOE": d[e].mean(), "mean_ADMIE": d[a].mean(),
                     "mean_diff": diff.mean(), "MAE_diff": diff.abs().mean(),
                     "share_hours_within_1pct": (diff.abs() <= 0.01 * d[a].abs()).mean(),
                     "mean_diff_night": night.mean(), "mean_diff_noon": noon.mean()})
    return pd.DataFrame(rows), J


def plot(J):
    pairs = [p for p in PAIRS if p[1] in J and p[2] in J]
    fig, axes = plt.subplots(len(pairs), 1, figsize=(12, 3 * len(pairs)), squeeze=False)
    week = J.index >= J.index.max() - pd.Timedelta(days=7)
    for ax, (label, e, a) in zip(axes[:, 0], pairs):
        ax.plot(J.index[week], J.loc[week, a], lw=2, label="ADMIE file")
        ax.plot(J.index[week], J.loc[week, e], lw=1.2, ls="--", label="ENTSO-E")
        ax.set_title(f"{label} (last week of the period)")
        ax.set_ylabel("MW")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "39_entsoe_vs_admie.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    download(token())
    E = build()
    res, J = compare(E)
    res.to_csv(RESULTS_DIR / "39_entsoe_vs_admie.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nENTSO-E vs ADMIE files, Greek local time:")
    print(res.round(3).to_string(index=False))
    print("\nHow to read it: corr ~1 and a small mean_diff = same data. A difference that is")
    print("large at noon but not at night points to rooftop solar being counted differently.")
    plot(J)


if __name__ == "__main__":
    main()
