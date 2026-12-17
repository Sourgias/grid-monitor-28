r"""
100_admie_history.py  -  has ADMIE's error shifted like this before? Year by year since 2021, ADMIE only, no models
---------------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31), read as in 36 / 80-86
Writes  : results\100_by_year.csv, results\100_year_changes.csv, results\100_monthly.csv

WHY
  2025 -> 2026: ADMIE's miss at the same surplus shrank, no-surplus hours got worse, and at night the
  renewables part of the error grew by about 100 MW (80-86). 2024 -> 2025 had already moved the other way.
  Question (17 Dec): look back instead of ahead. Did shifts of this size happen before (2021-2024)? If yes,
  2026 is ADMIE's normal drift; if not, 2026 stands out.

WHAT IT DOES (description only; changes no model)
  Same months every year, January - October, 2021 to 2026 (removes the season). Error = forecast - actual.
  Series (each: hours, MAE and bias):
    no-surplus hours              (ADMIE renewables forecast <= demand forecast)
    surplus 0-500 MW, 500-1,500 MW (shallow bands: they exist in every year; deeper bands do not before 2024)
    night 0-5h: net error, demand part (load_fc - load_scada), renewables part (res_fc - res_scada)
  1. Value of each series per year.
  2. Change from each year to the next, with a 90% day-block bootstrap interval, for MAE and bias.
     The 2025 -> 2026 row is the one to compare with.
  3. The same series month by month (for plots later).

HOW TO READ IT (written before running)
  2026 not unique : earlier year-to-year changes of similar size (e.g. about 100 MW in the night renewables
                    bias, or in the shallow-band bias), clearly outside 0.
  2026 stands out : earlier changes small or not clear, 2025 -> 2026 the largest.
  Caution: renewables grew every year, so some drift is expected; a band with few hours in early years is
  shown with its hour count, read it with care.

Run:  python 100_admie_history.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
YEARS = list(range(2021, 2027))
m36 = load_script("36_admie_error_model.py")


def boot_change(a, b, stat, n=1000, seed=100):
    """90% day-block bootstrap interval of stat(b) - stat(a); stat is 'mae' or 'bias'."""
    rng = np.random.default_rng(seed)
    f = (lambda v: v.abs()) if stat == "mae" else (lambda v: v)
    da = f(a).groupby(a.index.date).agg(["sum", "size"]).to_numpy()
    db = f(b).groupby(b.index.date).agg(["sum", "size"]).to_numpy()
    out = np.empty(n)
    for i in range(n):
        xa = da[rng.integers(0, len(da), len(da))]
        xb = db[rng.integers(0, len(db), len(db))]
        out[i] = xb[:, 0].sum() / xb[:, 1].sum() - xa[:, 0].sum() / xa[:, 1].sum()
    return np.percentile(out, [5, 95])


def main():
    pd.set_option("display.width", 230)
    h = m36.read(m36.HOURLY_FILE)
    h = h[(h.index >= pd.Timestamp("2021-01-01")) & (h.index < pd.Timestamp("2026-11-01"))]
    d = pd.DataFrame({"surplus": h["res_fc"] - h["load_fc"],
                      "net": h["residual_fc"] - h["residual_actual"],
                      "demand": h["load_fc"] - h["load_scada"],
                      "renewables": h["res_fc"] - h["res_scada"]})
    d = d[d.index.month <= 10]
    night = d.index.hour <= 5
    SERIES = {
        "no-surplus hours, net": (d["net"], d["surplus"] <= 0),
        "surplus 0-500, net": (d["net"], (d["surplus"] > 0) & (d["surplus"] <= 500)),
        "surplus 500-1,500, net": (d["net"], (d["surplus"] > 500) & (d["surplus"] <= 1500)),
        "night 0-5h, net": (d["net"], night),
        "night 0-5h, demand part": (d["demand"], night),
        "night 0-5h, renewables part": (d["renewables"], night),
    }

    # ---------------- 1. per year
    rows = []
    for name, (s, msk) in SERIES.items():
        for yr in YEARS:
            x = s[msk & (d.index.year == yr)].dropna()
            rows.append({"series": name, "year": yr, "hours": len(x),
                         "MAE": x.abs().mean() if len(x) else np.nan, "bias": x.mean() if len(x) else np.nan})
    Y = pd.DataFrame(rows)
    Y.to_csv(RESULTS / "100_by_year.csv", index=False)
    print("1. ADMIE's error per year, January-October (MW; forecast - actual):")
    for col in ["hours", "MAE", "bias"]:
        print(f"\n   {col}")
        print(Y.pivot(index="series", columns="year", values=col).loc[list(SERIES)].round(0).to_string())

    # ---------------- 2. year-to-year changes
    rows = []
    for name, (s, msk) in SERIES.items():
        for y0, y1 in zip(YEARS[:-1], YEARS[1:]):
            a = s[msk & (d.index.year == y0)].dropna()
            b = s[msk & (d.index.year == y1)].dropna()
            if len(a) < 48 or len(b) < 48:
                rows.append({"series": name, "change": f"{y0}->{y1}", "hours": f"{len(a)} / {len(b)}"})
                continue
            r = {"series": name, "change": f"{y0}->{y1}", "hours": f"{len(a)} / {len(b)}"}
            for stat, f in [("MAE", lambda v: v.abs().mean()), ("bias", lambda v: v.mean())]:
                lo, hi = boot_change(a, b, stat.lower())
                r[f"{stat} change"] = f(b) - f(a)
                r[f"{stat} 90%"] = f"[{lo:.0f}, {hi:.0f}]"
                r[f"{stat} clear"] = "yes" if (lo > 0 or hi < 0) else "no"
            rows.append(r)
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "100_year_changes.csv", index=False)
    print("\n2. Change from one year to the next (same months), 90% day-block bootstrap:")
    for name in SERIES:
        print(f"\n   {name}")
        print(C[C.series == name].drop(columns="series").round(0).to_string(index=False))

    # ---------------- 3. monthly, for plots
    allm = pd.DataFrame(index=pd.period_range("2021-01", "2026-10", freq="M"))
    for name, (s, msk) in SERIES.items():
        x = s[msk].dropna()
        g = x.groupby(x.index.to_period("M"))
        allm[f"{name} | bias"] = g.mean()
        allm[f"{name} | hours"] = g.size()
    allm.to_csv(RESULTS / "100_monthly.csv")
    print("\nSaved results\\100_*.csv")


if __name__ == "__main__":
    main()
