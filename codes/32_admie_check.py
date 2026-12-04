r"""
32_admie_check.py
-----------------
A full health check of the clean ADMIE table (output of 31), then a first look at what it shows.

Part A, is the data OK?
  A1 completeness: missing hours per column and the list of gaps
  A2 time grid: regular hourly steps, the two clock-change days look smooth
  A3 plausible values: ranges, negatives, zeros, stuck values (same number for hours)
  A4 spikes: jumps from one hour to the next, and hours far from the same hour of nearby weeks
  A5 consistency between sources: "missing PV" (forecast load - SCADA load) is ~0 at night and
     follows the sun; Crete cable is small
  A6 energy totals per month (sanity of the magnitudes)
Part B, what does it show?
  B1 daily profiles per season: load, RES, residual load (load - RES)
  B2 weekday vs weekend / holiday
  B3 when is the residual load lowest ("green hour") per month
  B4 ADMIE day-ahead forecast error (residual load) by month and by hour

Reads  : data\admie\prepared\admie_hourly.csv.gz
Writes : plots\32_*.png (one plot per file), results\32_admie_check_summary.csv
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=DeprecationWarning)

from paths import PROJECT_DIR, ADMIE_HOURLY
DATA = ADMIE_HOURLY
PLOTS = PROJECT_DIR / "plots"
RESULTS = PROJECT_DIR / "results"
PLOTS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

COLS = ["load_scada", "res_scada", "load_fc", "res_fc", "residual_actual", "residual_fc"]
JUMP_MW = 1500          # hour-to-hour change that deserves a look
STUCK_H = 6             # same value for this many hours in a row = suspicious
GR_HOLIDAYS = pd.to_datetime([
    # 2021
    "2021-01-01", "2021-01-06", "2021-03-15", "2021-03-25", "2021-04-30", "2021-05-01", "2021-05-02",
    "2021-05-03", "2021-06-20", "2021-06-21", "2021-08-15", "2021-10-28", "2021-12-25", "2021-12-26",
    # 2022
    "2022-01-01", "2022-01-06", "2022-03-07", "2022-03-25", "2022-04-22", "2022-04-24", "2022-04-25",
    "2022-05-01", "2022-06-12", "2022-06-13",
    "2022-08-15", "2022-10-28", "2022-12-25", "2022-12-26", "2023-01-01", "2023-01-06",
    "2023-02-27", "2023-03-25", "2023-04-14", "2023-04-17", "2023-05-01", "2023-06-05", "2023-08-15",
])
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}

summary = []


def note(check, result, ok):
    summary.append({"check": check, "result": result, "ok": ok})
    print(f"  [{'OK' if ok else '!!'}] {check}: {result}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=120)
    plt.close(fig)


df = pd.read_csv(DATA, index_col=0, parse_dates=True).sort_index()
print(f"{len(df)} hours, {df.index.min()} -> {df.index.max()}")

# ================================================================ A1 completeness
print("\n=== A1 completeness")
for c in COLS + ["crete_cable"]:
    n = df[c].isna().sum()
    note(f"missing hours in {c}", f"{n} ({n / len(df):.3%})", n / len(df) < 0.01)
gaps = []
for c in ["load_scada", "res_scada", "load_fc", "res_fc"]:
    m = df[c].isna()
    run = (m != m.shift()).cumsum()
    for _, g in df[m].groupby(run[m]):
        gaps.append({"column": c, "start": g.index[0], "hours": len(g)})
gaps = pd.DataFrame(gaps)
if len(gaps):
    print("  gaps (start, length in hours):")
    print(gaps.sort_values("hours", ascending=False).head(12).to_string(index=False))

# ================================================================ A2 time grid
print("\n=== A2 time grid")
step = df.index.to_series().diff().dropna()
odd = step[step != pd.Timedelta("1h")]
n_march = sum(pd.Timestamp(d) in df.index.normalize() for d in ("2021-03-28", "2022-03-27", "2023-03-26"))
note("steps that are not 1 hour", f"{len(odd)} " + str([f"{t} (+{s})" for t, s in odd.items()][:4]),
     len(odd) <= n_march)   # each March change (02:00 -> 04:00 local) gives one 2-hour step: expected
for day in ("2021-03-28", "2021-10-31", "2022-03-27", "2022-10-30", "2023-03-26"):
    if pd.Timestamp(day) in df.index.normalize():
        d = df.loc[day, "load_scada"]
        jump = d.diff().abs().max()
        note(f"clock-change day {day}: biggest hourly jump in load", f"{jump:.0f} MW", jump < JUMP_MW)

# ================================================================ A3 plausible values
print("\n=== A3 plausible values (MW)")
print(df[COLS + ["crete_cable", "embedded_pv_est"]].describe().T[["min", "25%", "50%", "75%", "max"]].round(0).to_string())
for c in ["load_scada", "load_fc"]:
    note(f"{c} within 1,000-12,000 MW", f"min {df[c].min():.0f}, max {df[c].max():.0f}",
         df[c].min() > 1000 and df[c].max() < 12000)
for c in ["res_scada", "res_fc"]:
    note(f"{c} not negative", f"min {df[c].min():.0f}", df[c].min() >= 0)
for c in ["load_scada", "res_scada", "load_fc", "res_fc"]:
    s = df[c]
    same = s.diff().eq(0)
    run_id = (~same).cumsum()
    longest = same.groupby(run_id).sum().max() + 1
    note(f"{c} longest run of an identical value", f"{longest} h", longest < STUCK_H)

# ================================================================ A4 spikes
print("\n=== A4 spikes")
for c in ["load_scada", "res_scada", "residual_actual"]:
    j = df[c].diff().abs()
    big = j[j > JUMP_MW]
    note(f"{c}: hour-to-hour jumps > {JUMP_MW} MW", f"{len(big)}" +
         (f", largest {big.max():.0f} at {big.idxmax()}" if len(big) else ""), len(big) < 10)
    # compare with the same hour 1 and 2 weeks before and after
    ref = pd.concat([df[c].shift(k) for k in (-336, -168, 168, 336)], axis=1)
    med, mad = ref.median(axis=1), (ref.sub(ref.median(axis=1), axis=0)).abs().median(axis=1)
    z = (df[c] - med) / (1.4826 * mad.replace(0, np.nan))
    out = z[z.abs() > 6]
    note(f"{c}: hours far from the same hour of nearby weeks (|z|>6)", f"{len(out)}" +
         (f", e.g. {out.abs().idxmax()}" if len(out) else ""), len(out) < 0.002 * len(df))

# ================================================================ A5 consistency
print("\n=== A5 consistency between measurements and forecasts")
night = df.index.hour.isin([0, 1, 2, 3, 4])
noon = df.index.hour.isin([11, 12, 13, 14])
e = df["embedded_pv_est"]
note("missing PV at night (should be ~0)", f"mean {e[night].mean():.0f} MW", abs(e[night].mean()) < 300)
note("missing PV at noon (should be large, rooftop PV)", f"mean {e[noon].mean():.0f} MW", e[noon].mean() > 1000)
noon_month = e[noon].groupby(df.index[noon].month).mean().round(0)
print("  missing PV at noon by month (should follow the sun, and grow as more PV is installed):")
print("  " + "  ".join(f"{m}:{v:.0f}" for m, v in noon_month.items()))
note("Crete cable is small", f"{df['crete_cable'].abs().quantile(0.99):.0f} MW (99th pct, abs)",
     df["crete_cable"].abs().quantile(0.99) < 500)

fig, ax = plt.subplots(figsize=(11, 4))
e.groupby([df.index.month, df.index.hour]).mean().unstack(0).plot(ax=ax, legend=False, cmap="viridis")
ax.set_title("forecast load - SCADA load by hour, one line per month: the rooftop PV the SCADA does not see")
ax.set_xlabel("hour"); ax.set_ylabel("MW")
save(fig, "32_missing_pv_by_hour.png")

# ================================================================ A6 energy totals
print("\n=== A6 energy per month (GWh)")
monthly = (df[["load_scada", "res_scada", "load_fc", "res_fc"]].resample("MS").sum() / 1000).round(0)
monthly["RES share (SCADA)"] = (df["res_scada"].resample("MS").sum() / df["load_scada"].resample("MS").sum()).round(2)
monthly["RES share (forecast)"] = (df["res_fc"].resample("MS").sum() / df["load_fc"].resample("MS").sum()).round(2)
print(monthly.to_string())

# ================================================================ B1 daily profiles per season
print("\n=== B1 daily profiles per season (mean MW)")
season = df.index.month.map(SEASON)
for c, title in [("load_fc", "total load (forecast files)"), ("load_scada", "load seen by the grid (SCADA)"),
                 ("res_fc", "total RES (forecast files)"), ("residual_actual", "residual load = load - RES")]:
    prof = df[c].groupby([season, df.index.hour]).mean().unstack(0)[["winter", "spring", "summer", "autumn"]]
    fig, ax = plt.subplots(figsize=(10, 4))
    prof.plot(ax=ax, marker=".")
    ax.set_title(f"{title}: mean by hour and season"); ax.set_xlabel("hour"); ax.set_ylabel("MW")
    save(fig, f"32_profile_{c}.png")
prof_res = df["residual_actual"].groupby([season, df.index.hour]).mean().unstack(0)
print("  residual load, min and max hour per season:")
for s in ["winter", "spring", "summer", "autumn"]:
    p = prof_res[s]
    print(f"    {s:7s} lowest {p.idxmin():02d}:00 ({p.min():.0f} MW), highest {p.idxmax():02d}:00 ({p.max():.0f} MW)")

# ================================================================ B2 weekday vs weekend
off = (df.index.dayofweek >= 5) | df.index.normalize().isin(GR_HOLIDAYS)
wk = df.groupby([np.where(off, "weekend / holiday", "weekday"), df.index.hour])["residual_actual"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(10, 4))
wk.plot(ax=ax, marker=".")
ax.set_title("residual load: weekday vs weekend / holiday"); ax.set_xlabel("hour"); ax.set_ylabel("MW")
save(fig, "32_weekday_weekend.png")
print(f"\n=== B2 residual load, weekday minus weekend/holiday: {(wk['weekday'] - wk['weekend / holiday']).mean():.0f} MW on average")

# ================================================================ B3 green hour per month
print("\n=== B3 the lowest residual-load hour of each day ('green hour'), by month")
ra = df["residual_actual"].dropna()
daily_min_hour = ra.groupby(ra.index.normalize()).idxmin().dt.hour   # days without data dropped first (newer pandas raises otherwise)
gh = daily_min_hour.groupby(daily_min_hour.index.month).agg(lambda h: h.value_counts().index[0])
share_midday = daily_min_hour.groupby(daily_min_hour.index.month).apply(lambda h: h.between(10, 15).mean())
print(pd.DataFrame({"most common lowest hour": gh, "share of days lowest in 10-15h": share_midday.round(2)}).to_string())
heat = df["residual_actual"].groupby([df.index.hour, df.index.to_period("M")]).mean().unstack()
fig, ax = plt.subplots(figsize=(12, 5))
im = ax.imshow(heat, aspect="auto", cmap="RdYlGn_r", origin="lower")
ax.set_yticks(range(0, 24, 3)); ax.set_yticklabels([f"{h:02d}:00" for h in range(0, 24, 3)])
ax.set_xticks(range(len(heat.columns))); ax.set_xticklabels([str(p) for p in heat.columns], rotation=45)
ax.set_title("residual load by hour and month (green = low = spare renewable power)")
fig.colorbar(im, ax=ax, label="MW")
save(fig, "32_residual_heatmap.png")

# ================================================================ B4 ADMIE forecast error
print("\n=== B4 ADMIE day-ahead forecast of the residual load")
err = df["residual_fc"] - df["residual_actual"]
m = pd.DataFrame({"MAE (MW)": err.abs().resample("MS").mean(), "bias (MW)": err.resample("MS").mean(),
                  "MAE % of mean": (err.abs().resample("MS").mean() / df["residual_actual"].resample("MS").mean() * 100)})
print(m.round(1).to_string())
note("overall MAE", f"{err.abs().mean():.0f} MW, bias {err.mean():.0f} MW", True)
fig, ax = plt.subplots(figsize=(10, 4))
err.abs().groupby(df.index.hour).mean().plot.bar(ax=ax, color="C0")
ax.set_title("ADMIE day-ahead residual-load forecast: mean absolute error by hour"); ax.set_ylabel("MW")
save(fig, "32_admie_error_by_hour.png")

pd.DataFrame(summary).to_csv(RESULTS / "32_admie_check_summary.csv", index=False)
bad = [s for s in summary if not s["ok"]]
print(f"\n{len(summary) - len(bad)} checks OK, {len(bad)} to look at" + (": " + "; ".join(b["check"] for b in bad) if bad else ""))
print(f"plots: {PLOTS}\\32_*.png")
