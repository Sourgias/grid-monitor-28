r"""
121_report_figures.py  -  numbers and figures for the project report
---------------------------------------------------------------------
Needs   : hourly table (31), results\108_predictions.csv.gz, results\page_hourly_all.csv (119), page_patterns.csv (120)
Writes  : results\121_years.csv, 121_daytype.csv, 121_months.csv, 121_reduction.csv, 121_by_renewables.csv, plots\121_seasons.png, 121_example_day.png,
          121_error_by_surplus.png

  Years, day types and months describe MEASURED, grid-metered demand and wind + solar (rooftop solar and parks on the local
  networks are not metered; they lower demand). The forecast_ columns are ADMIE's day-ahead forecasts, which include them.
  Reduction: how much smaller the error is than ADMIE's, with a 95% interval from resampling whole weeks.

Run:  python 121_report_figures.py            (under a minute)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

R, PLOTS = PROJECT_DIR / "results", PROJECT_DIR / "plots"
s120 = load_script("120_simple_rule.py")
m36, PERIODS = s120.m36, s120.PERIODS
ADMIE, OURS, GREEN, INK = "#2f6fd0", "#d9600f", "#1f8f68", "#1d1d1b"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.grid": True, "grid.color": "#e6e4de", "axes.axisbelow": True})
MW = lambda v, _=None: f"{v:,.0f}".replace("-", "−")


def main():
    PLOTS.mkdir(exist_ok=True)
    h = m36.read(PROJECT_DIR / "data" / "admie" / "prepared" / "admie_hourly.csv.gz")
    h = h[~h.index.duplicated()]
    g = h.loc[:"2026-12-08 23:00", ["load_scada", "res_scada"]].dropna()
    g = g[~((g.load_scada < 100) & (g.res_scada < 5))].rename(columns={"load_scada": "d", "res_scada": "r"})
    g["net"], g["year"], g["hour"] = g.d - g.r, g.index.year, g.index.hour
    mid, night, eve = g.hour.between(11, 15), g.hour < 5, g.hour.between(18, 22)
    Y = pd.DataFrame({"demand": g.groupby("year").d.mean(), "renewables": g.groupby("year").r.mean(),
                      "share_%": 100 * g.groupby("year").r.sum() / g.groupby("year").d.sum(),
                      "renewables_midday": g[mid].groupby("year").r.mean(), "renewables_night": g[night].groupby("year").r.mean(),
                      "demand_midday": g[mid].groupby("year").d.mean(), "demand_evening": g[eve].groupby("year").d.mean(),
                      "net_midday": g[mid].groupby("year").net.mean(), "net_evening": g[eve].groupby("year").net.mean(),
                      "surplus_hours": (g.net < 0).groupby(g.year).sum(), "hours": g.groupby("year").size()})
    # the meters see only the main grid; ADMIE's own forecasts also cover rooftop solar and the parks on the local networks (43-45)
    w = h.loc[:"2026-12-08 23:00", ["load_fc", "res_fc"]].dropna().groupby(lambda t: t.year).mean()
    Y["forecast_demand"], Y["forecast_renewables"], Y["forecast_share_%"] = w.load_fc, w.res_fc, 100 * w.res_fc / w.load_fc
    Y.round(1).to_csv(R / "121_years.csv")
    print("Per year (MW; 2026 to 8 Dec)\n" + Y.round(1).T.to_string())
    x = Y.net_evening - Y.net_midday
    print("Evening (18-22) minus midday (11-15) net load\n" + x.round(0).to_string())
    # the climb from the lowest to the highest net load of the same day
    c = g.groupby([g.index.normalize()]).net.agg(["min", "max", "size"]).query("size >= 23")
    print("Mean daily climb, lowest to highest net load\n" + (c["max"] - c["min"]).groupby(c.index.year).mean().round(0).to_string())

    q = g[g.year >= 2024]
    kind = np.where(q.index.dayofweek < 5, "Mon-Fri", np.where(q.index.dayofweek == 5, "Saturday", "Sunday"))
    T = q.groupby([q.year, kind]).agg(demand=("d", "mean"), renewables=("r", "mean"), surplus_share=("net", lambda v: 100 * (v < 0).mean())).round(1)
    T.to_csv(R / "121_daytype.csv")
    print("\nDay type\n" + T.to_string())
    M = g[g.year == 2026].groupby(g.index[g.year == 2026].month).agg(demand=("d", "mean"), renewables=("r", "mean"), surplus_hours=("net", lambda v: int((v < 0).sum()))).round(0)
    M.to_csv(R / "121_months.csv")
    print("\n2026 by month\n" + M.to_string())
    for k, v in (("highest demand", g.d.idxmax()), ("highest renewables", g.r.idxmax()), ("lowest net load", g.net.idxmin())):
        print(k, v, g.loc[v, ["d", "r", "net"]].round(0).to_dict())

    P = m36.read(R / "108_predictions.csv.gz")
    y, adm = P["actual"], h["residual_fc"].reindex(P.index)
    e = {"ADMIE": (adm - y).abs(), "Model 1": (P[s120.M1] - y).abs(), "Model 2": (P[s120.M2] - y).abs()}
    rows = []
    for m in ("Model 1", "Model 2"):
        for p, lim in PERIODS.items():
            d = pd.DataFrame({"a": in_period(e["ADMIE"], lim), "m": in_period(e[m], lim)}).dropna()
            k = d.groupby(d.index.normalize()).agg(["sum", "size"]).to_numpy()
            rng, n = np.random.default_rng(42), len(k)
            i = (rng.integers(0, n - 6, (4000, int(np.ceil(n / 7))))[:, :, None] + np.arange(7)).reshape(4000, -1)[:, :n]
            cut = 100 * (1 - k[i, 2].sum(1) / k[i, 0].sum(1))
            rows.append({"model": m, "period": p, "cut_%": 100 * (1 - d.m.mean() / d.a.mean()), "lo": np.percentile(cut, 2.5), "hi": np.percentile(cut, 97.5)})
    C = pd.DataFrame(rows).round(1)
    C.to_csv(R / "121_reduction.csv", index=False)
    print("\nSmaller error than ADMIE, %, whole weeks resampled\n" + C.to_string(index=False))

    # ADMIE's error by the renewables it expects (does it grow in a straight line, as in Kazmi & Tao 2022?)
    v = h.loc["2024-04-01":"2026-12-08 23:00", ["res_fc", "residual_fc", "residual_actual"]].dropna()
    G = (v.residual_fc - v.residual_actual).abs().groupby(pd.cut(v.res_fc, [-1, 1000, 2000, 4000, 6000, 1e9], right=False,
        labels=["below 1 GW", "1-2 GW", "2-4 GW", "4-6 GW", "above 6 GW"]), observed=True).agg(["size", "mean"]).round(1)
    G.to_csv(R / "121_by_renewables.csv")
    print("\nADMIE's MAE by the renewables it expects, Apr 2024 - 8 Dec 2026\n" + G.to_string())

    T = pd.read_csv(R / "page_patterns.csv")
    f, ax = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True, constrained_layout=True)
    for i, yr in enumerate((2021, 2026)):
        for j, s in enumerate(("Winter", "Spring", "Summer", "Autumn")):
            q, x = T[(T.year == yr) & (T.season == s)], ax[i, j]
            x.plot(q.hour, q.demand, color=INK, lw=2.3, label="Demand")
            x.plot(q.hour, q.renewables, color=GREEN, lw=2.3, label="Wind and solar")
            x.set_title(f"{s} {yr}", fontsize=12, loc="left")
            x.set_ylim(0, 7600)
            x.set_xticks([0, 6, 12, 18], ["00:00", "06:00", "12:00", "18:00"])
            x.yaxis.set_major_formatter(MW)
        ax[i, 0].set_ylabel("MW")
    f.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False)
    f.savefig(PLOTS / "121_seasons.png", dpi=130)

    H = pd.read_csv(R / "page_hourly_all.csv")
    q = H[H.date == "2026-06-06"]
    f, x = plt.subplots(figsize=(12, 5), constrained_layout=True)
    x.fill_between(q.hour, q.band_lo, q.band_hi, color=OURS, alpha=.15, lw=0, label="Model 1, likely range (90%)")
    x.plot(q.hour, q.net_admie, color=ADMIE, ls="--", lw=2.3, label="ADMIE")
    x.plot(q.hour, q.net_ours, color=OURS, lw=2.3, label="Model 1")
    x.plot(q.hour, q.net_actual, color=INK, lw=2.3, label="What happened")
    x.axhline(0, color="#999999", lw=1)
    x.set_ylabel("Net load, MW")
    x.set_xticks(range(0, 24, 3), [f"{k:02d}:00" for k in range(0, 24, 3)])
    x.yaxis.set_major_formatter(MW)
    x.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(.5, 1.13))
    f.savefig(PLOTS / "121_example_day.png", dpi=130)

    B = pd.DataFrame({"adm": adm, "ADMIE": e["ADMIE"], "Model 1": e["Model 1"]})["2026-01-01":"2026-10-31"]
    B["band"] = pd.cut(-B.adm, [-1e9, 0, 500, 1500, 3000, 1e9], labels=["No surplus", "Up to 500 MW", "500–1,500 MW", "1,500–3,000 MW", "Above 3,000 MW"])
    b = B.groupby("band", observed=True)[["ADMIE", "Model 1"]].mean()
    print("\nMAE by expected surplus, Jan-Oct 2026\n" + b.round(0).to_string())
    f, x = plt.subplots(figsize=(12, 4.6), constrained_layout=True)
    k = np.arange(len(b))
    for o, c, col in ((-.2, "ADMIE", ADMIE), (.2, "Model 1", OURS)):
        bars = x.bar(k + o, b[c], .38, color=col, label=c)
        x.bar_label(bars, labels=[MW(v) for v in b[c]], padding=3)
    x.set_xticks(k, b.index)
    x.grid(axis="x", visible=False)
    x.set_ylabel("Average error, MW")
    x.set_xlabel("Surplus that ADMIE expects")
    x.yaxis.set_major_formatter(MW)
    x.legend(frameon=False, loc="upper left")
    f.savefig(PLOTS / "121_error_by_surplus.png", dpi=130)


if __name__ == "__main__":
    main()
