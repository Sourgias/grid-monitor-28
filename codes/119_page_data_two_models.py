r"""
119_page_data_two_models.py  -  data for the web page: Model 1, Model 2 and days up to 8 December 2026
--------------------------------------------------------------------------------------------------------
Needs   : results\53_, 70_, 71_, 108_predictions.csv.gz, results\page_hourly.csv, page_daily.csv (47), hourly table (31),
          weather (34, 48), day-ahead prices (55), imbalance_hourly.csv.gz (113), results\109_, 114_, 115_, 116_*.csv
Writes  : results\page_hourly_all.csv, results\page_daily_all.csv  (replace those of 54 / 55)
          results\page_scores.csv, page_when.csv, page_orders.csv, page_price_miss.csv, page_cost.csv  (small tables)

WHAT CHANGES AGAINST 54
  - "ours" from April 2024 is Model 1 = tuned C2 (70), not C2 before tuning (53); the 90% band is rebuilt on its errors.
  - Model 2 = L5 + tuned C2 (71) is added where it exists (22,080 hours; empty for the rest).
  - Days up to 8 December 2026. Day-ahead prices still end on 31 October 2026.
  - The 8 broken hours of 118 have no measurement here, so they do not count in a day's error.
  - Hours with a curtailment order (113) per day, from 18 July 2025.
  - "solar switched off (curtailment)" becomes "less midday wind & solar than ADMIE forecast": 115 showed that
    orders alone do not explain the misses, so the page must not name a cause we have not measured.

Run:  python 119_page_data_two_models.py            (under a minute)
"""
import numpy as np
import pandas as pd

from common import load_script

m54 = load_script("54_page_data_2024_26.py")
R, read0 = m54.R, m54.read
END = "2026-12-08 23:00"
CAUSE = "less midday wind & solar than ADMIE forecast"


def read(path):
    d = read0(path)
    name = str(path)
    if "53_predictions" in name:
        d.columns = [c.strip() for c in d.columns]
        d = d[(d.index >= m54.START) & (d.index <= END)].copy()
        d[m54.OURS] = read0(R / "70_predictions.csv.gz")["C2 tuned"].reindex(d.index)
        d.loc[broken(read0(m54.HOURLY)).reindex(d.index).fillna(False).astype(bool), "actual"] = np.nan
    if name == str(m54.HOURLY):
        d = d.copy()
        d.loc[broken(d), ["load_scada", "res_scada", "residual_actual"]] = np.nan
    return d


def broken(h):
    return (h["load_scada"] < 100) & (h["res_scada"] < 5)          # as 118


def main():
    m54.read = read
    m54.main()                                                     # writes the two page files, without prices
    H, D = pd.read_csv(R / "page_hourly_all.csv", dtype={"outside": str}), pd.read_csv(R / "page_daily_all.csv")

    t = pd.to_datetime(H["date"]) + pd.to_timedelta(H["hour"], unit="h")
    p = pd.read_csv(m54.PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz")
    H = H.merge(p[["date", "hour", "price"]].round(2), on=["date", "hour"], how="left")
    m2 = read0(R / "108_predictions.csv.gz")["L5 + C2 [Model 2]"]
    H["net_m2"] = m2.reindex(pd.DatetimeIndex(t)).round(0).to_numpy()
    # the two simpler forecasts the simulator can also show, from April 2024 as Model 1 and Model 2
    raw = read0(m54.PROJECT_DIR / "data" / "admie" / "prepared" / "admie_hourly.csv.gz")
    raw = raw[~raw.index.duplicated()]
    simple = {"net_sim": read0(R / "60_predictions.csv.gz")["Analog ensemble (picked on validation)"],
              "net_week": raw["residual_actual"].mask(broken(raw)).shift(freq="7D")}
    for k, v in simple.items():
        H[k] = v.reindex(pd.DatetimeIndex(t)).where(pd.DatetimeIndex(t) >= "2024-04-01").round(0).to_numpy()

    # their 90% bands, by the same recipe as Model 1's (54: past year of errors per hour of day, month by month, wider on
    # high-risk days). Before a model's first forecasts its past errors are ADMIE's minus the usual offset, as for Model 1;
    # the same hour last week has its own errors from the start.
    h = m54.read(m54.HOURLY)
    lv = m54.risk_levels(h)
    i = pd.DatetimeIndex(t)
    now = i >= "2024-04-01"
    for k in ("net_m2", "net_sim", "net_week"):
        P = pd.DataFrame({m54.OURS: H[k].to_numpy(), "actual": H["net_actual"].to_numpy()}, index=i)[now]
        past = h.assign(residual_fc=raw["residual_actual"].mask(broken(raw)).shift(freq="7D").reindex(h.index)) if k == "net_week" else h
        lo, hi, _, _ = m54.band(P, past, lv)
        for side, v in (("lo", lo), ("hi", hi)):
            H[f"{side}{k[3:]}"] = np.nan
            H.loc[now, f"{side}{k[3:]}"] = v.round(0).to_numpy()

    x = H.assign(e2=(H["net_m2"] - H["net_actual"]).abs(), le0=(H["price"] <= 0).astype(int))
    day = x.groupby("date").agg(mae_m2=("e2", "mean"), n2=("e2", "count"), price_mean=("price", "mean"), price_min=("price", "min"),
                                hours_le0=("le0", "sum"), np_=("price", "count")).reset_index()
    day.loc[day.n2 < 18, "mae_m2"] = np.nan
    day["mae_m2"] = day["mae_m2"].round(0)
    for k in simple:                                               # same rule: at least 18 hours, else no daily error
        e = (H[k] - H["net_actual"]).abs().groupby(H["date"]).agg(["mean", "count"])
        day["mae" + k[3:]] = day["date"].map(e["mean"].where(e["count"] >= 18)).round(0)
    day["hours_le0"] = day["hours_le0"].where(day.np_ > 0).astype("Int64")
    c = read0(m54.PROJECT_DIR / "data" / "imbalance" / "prepared" / "imbalance_hourly.csv.gz")["curt"]
    c = (c > 0).where(c.notna()).groupby(c.index.normalize()).sum(min_count=20)
    c.index = c.index.strftime("%Y-%m-%d")
    D = D.drop(columns=["price_mean", "price_min", "hours_le0"], errors="ignore").merge(day.drop(columns=["n2", "np_"]), on="date", how="left")
    D["order_hours"] = pd.to_numeric(D["date"].map(c)).astype("Int64")
    D["cause"] = D["cause"].replace("solar switched off (curtailment)", CAUSE)
    dd = pd.to_datetime(D["date"])                                 # 54 called every day without 24 hours a clock-change day
    clock = (dd.dt.month.isin([3, 10])) & (dd.dt.dayofweek == 6) & (dd.dt.day >= 25)
    D["dst_day"] = clock.astype(int)
    D["hours_missing"] = (24 - (clock & (dd.dt.month == 3)).astype(int) - D["hours"]).clip(lower=0)
    D["model"] = D["model"].replace("final (53, C2)", "Model 1 (70)")
    H.to_csv(R / "page_hourly_all.csv", index=False)
    D.to_csv(R / "page_daily_all.csv", index=False)

    # ---------------- small tables for the Results tab, straight from the result files
    s = pd.read_csv(R / "107_seasonal_baseline.csv", index_col=0)
    q = read0(R / "108_predictions.csv.gz")["actual"].dropna()                 # similar days (60) on the same hours as 107
    q = pd.DataFrame({"actual": q, "f": read0(R / "60_predictions.csv.gz")["Analog ensemble (picked on validation)"].reindex(q.index)}).dropna()
    for c_, x, y in [("validation", "2024-04-01", "2025-12-31"), ("test 2026", "2026-01-01", "2026-10-31"), ("fresh", "2026-11-01", "2026-12-08")]:
        z = q.loc[x:y]
        assert len(z) == s.loc["hours", c_], f"similar days: other hours than 107 in {c_}"
        s.loc["similar days (60)", c_] = (z["f"] - z["actual"]).abs().mean()
    names = [("admie", "ADMIE, as published", "ADMIE published"), ("naive", "Same hour last week", "seasonal naive (same hour, 7 days ago)"),
             ("similar", "Similar days", "similar days (60)"), ("m1", "Model 1, the correction", "tuned C2 (70)"),
             ("m2", "Model 2, the blend", "blend L5 + C2 (71)")]
    a = s.loc["ADMIE published"]
    S = pd.DataFrame([{"id": i, "forecast": n, "val": s.loc[k, "validation"], "test": s.loc[k, "test 2026"], "new": s.loc[k, "fresh"],
                       **{f"{o}_less": 100 * (1 - s.loc[k, c_] / a[c_]) for o, c_ in [("val", "validation"), ("test", "test 2026"), ("new", "fresh")]}}
                      for i, n, k in names]).round(1)
    S.loc[S["id"] == "naive", ["val_less", "test_less", "new_less"]] = np.nan
    S.to_csv(R / "page_scores.csv", index=False)

    # ordinary hours against surplus hours (ADMIE expects more wind and sun than demand), Jan-Oct 2026, all five on the same hours
    z = read0(R / "108_predictions.csv.gz").loc["2026-01-01":"2026-10-31"]
    h = read0(m54.PROJECT_DIR / "data" / "admie" / "prepared" / "admie_hourly.csv.gz")
    h = h[~h.index.duplicated()]
    P = pd.DataFrame({"admie": h["residual_fc"].reindex(z.index), "naive": h["residual_actual"].shift(freq="7D").reindex(z.index),
                      "similar": read0(R / "60_predictions.csv.gz")["Analog ensemble (picked on validation)"].reindex(z.index),
                      "m1": z["tuned C2 [Model 1]"], "m2": z["L5 + C2 [Model 2]"]})
    err, sur = P.sub(z["actual"], axis=0).abs(), P["admie"] < 0
    pd.DataFrame({"id": P.columns, "ordinary": err[~sur].mean().round(1).values, "surplus": err[sur].mean().round(1).values,
                  "all": err.mean().round(1).values}).to_csv(R / "page_split.csv", index=False)

    w = pd.read_csv(R / "109_where_models_differ.csv")
    w = w[w["period"].isin(["of which 2025", "test 2026", "fresh"])].copy()
    w["verdict"] = np.where(w["ci_hi"] < 0, "Model 2 clearly better", np.where(w["ci_lo"] > 0, "Model 2 clearly worse", "no clear difference"))
    w["period"] = w["period"].replace({"of which 2025": "2025", "test 2026": "Jan–Oct 2026", "fresh": "1 Nov – 8 Dec 2026"})
    w["hours"] = w["hours"].replace({"no surplus": "No surplus", "surplus": "Surplus", "surplus > 1,500 MW": "Surplus above 1,500 MW"})
    w = w.rename(columns={"Model 1": "m1", "Model 2": "m2", "M2 - M1": "diff"})
    w["key"] = w["hours"] + ", " + w["period"]
    w["o"] = w["hours"].map({"No surplus": 0, "Surplus": 1, "Surplus above 1,500 MW": 2})
    w.sort_values("o", kind="stable")[["key", "hours", "period", "m1", "m2", "diff", "verdict"]].round(1).to_csv(R / "page_when.csv", index=False)

    b, k = pd.read_csv(R / "115_by_flag.csv"), pd.read_csv(R / "115_compare.csv")
    rows = []
    for band, lab in [("0-500", "0–500 MW"), ("500-1500", "500–1,500 MW"), ("1500-3000", "1,500–3,000 MW"), ("> 3000", "Above 3,000 MW")]:
        g = b[b["surplus"] == band].set_index("hours are")
        q = k[(k["surplus"] == band) & (k["forecast"] == "ADMIE")].iloc[0]
        rows.append({"band": lab, "share": g.loc["curtailed", "% of the band"], "with_order": g.loc["curtailed", "bias ADMIE"], "without": g.loc["not", "bias ADMIE"],
                     "diff": q["bias curtailed - not"], "verdict": "clearly larger with orders" if q["clear"] == "yes" else "no clear difference"})
    pd.DataFrame(rows).round(0).to_csv(R / "page_orders.csv", index=False)

    j = pd.read_csv(R / "116_adjusted.csv")
    j = j[j["effect of"] == "price <= 0"]
    rows = [{"hours": lab, "net": j[(j.hours == h) & (j.target == "bias")].MW.iloc[0], "res": j[(j.hours == h) & (j.target == "renewables miss")].MW.iloc[0]}
            for h, lab in [("all surplus hours", "All surplus hours"), ("surplus > 1500", "Surplus above 1,500 MW"), ("from 18 Jul 2025, no order", "Hours without a curtailment order")]]
    pd.DataFrame(rows).round(0).to_csv(R / "page_price_miss.csv", index=False)

    z = pd.read_csv(R / "114_cost.csv").pivot_table(index=["period", "hours"], columns="forecast", values="EUR per hour")
    v = pd.read_csv(R / "114_compare.csv")
    v = v[(v["difference"] == "Model 1 - ADMIE") & (v["prices"] == "all prices")].set_index(["period", "hours"])["verdict"]
    rows = [{"period": lab, "admie": z.loc[(q, "all"), "ADMIE"], "m1": z.loc[(q, "all"), "Model 1"], "m2": z.loc[(q, "all"), "Model 2"],
             "verdict": {"clearly CHEAPER": "Model 1 clearly lower", "not clear": "no clear difference"}[v[(q, "all")]]}
            for q, lab in [("val. old price rule", "Apr 2024 – 17 Jul 2025"), ("val. new price rule", "18 Jul – Dec 2025"), ("test 2026", "Jan–Oct 2026")]]
    pd.DataFrame(rows).round(0).to_csv(R / "page_cost.csv", index=False)

    print(f"\nPage: {len(H):,} hours, {len(D)} days to {D['date'].max()}; Model 2 in {H['net_m2'].notna().sum():,} hours")
    for f in ("scores", "when", "orders", "price_miss", "cost"):
        print(f"\npage_{f}.csv\n" + pd.read_csv(R / f"page_{f}.csv").to_string(index=False))


if __name__ == "__main__":
    main()
