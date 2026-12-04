r"""
55_prices.py  -  Greek day-ahead electricity prices next to our grid data
---------------------------------------------------------------------------------------
Needs   : data\raw\Greece.csv  (Ember, "European Wholesale Electricity Price Data", hourly, downloaded
          by hand from ember-energy.org; Ember takes it from ENTSO-E and cleans it).
          Also found if moved to data\prices\raw\Greece.csv.  The raw file is only read, never changed.
          results\page_hourly_all.csv, results\page_daily_all.csv  (54)
Writes  : data\prices\prepared\prices_hourly.csv.gz     date, hour (local), price (EUR/MWh)
          results\55_price_year.csv        per year: mean/min/max, hours at or below zero, below zero,
                                           correlation of price with net load and with demand
          results\55_price_by_net.csv      price per net-load bucket (April 2024 - October 2026)
          results\55_price_zero_hour.csv   hours at or below zero, per hour of day and year
          results\55_price_month.csv       per month: mean price, days with at least one hour <= 0
          results\55_price_error.csv       forecast error in hours with price <= 0 vs the rest
          results\55_price_bad_days.csv    bad days (54) vs days with a price <= 0
          results\page_hourly_all.csv, results\page_daily_all.csv   same files, with price columns added

Notes
  - Ember gives one price per hour with both UTC and Greek local time. We join on local date + hour,
    the same clock as the ADMIE files. On the autumn clock change the repeated hour is averaged.
  - From October 2025 the day-ahead market clears in 15-minute steps; Ember's file is already hourly.
  - 29 and 30 November 2024 (24 hours) are missing in Ember's file; they stay empty.
"""

import pandas as pd

from paths import PROJECT_DIR

R = PROJECT_DIR / "results"
CANDIDATES = [PROJECT_DIR / "data" / "prices" / "raw" / "Greece.csv",
              PROJECT_DIR / "data" / "raw" / "Greece.csv"]
OUT_PRICES = PROJECT_DIR / "data" / "prices" / "prepared" / "prices_hourly.csv.gz"
START, END = "2022-07-01", "2026-10-31"
EXT_START = "2024-04-01"          # the period of our final model (53 C2)
NET_BINS = [-9000, 0, 1000, 2000, 3000, 4000, 5000, 6000, 12000]


def read_prices():
    src = next((p for p in CANDIDATES if p.exists()), None)
    if src is None:
        raise FileNotFoundError("Greece.csv not found in: " + ", ".join(str(p) for p in CANDIDATES))
    d = pd.read_csv(src)
    need = ["Datetime (UTC)", "Datetime (Local)", "Price (EUR/MWhe)"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise ValueError(f"{src.name}: missing columns {miss}; found {list(d.columns)}")
    utc = pd.to_datetime(d["Datetime (UTC)"], utc=True)
    local = pd.to_datetime(d["Datetime (Local)"])
    same = (utc.dt.tz_convert("Europe/Athens").dt.tz_localize(None) == local).mean()
    print(f"read {src}: {len(d):,} rows, {utc.min():%Y-%m-%d} .. {utc.max():%Y-%m-%d}")
    print(f"  duplicates (UTC): {utc.duplicated().sum()}   empty prices: {d[need[2]].isna().sum()}"
          f"   local time = Athens time: {same:.1%}")
    full = pd.date_range(utc.min(), utc.max(), freq="h")
    gaps = full.difference(utc)
    if len(gaps):
        days = pd.Series(gaps.tz_convert("Europe/Athens").date).value_counts().sort_index()
        print(f"  missing hours: {len(gaps)} on " + ", ".join(f"{k} ({v})" for k, v in days.items()))
    p = pd.DataFrame({"date": local.dt.strftime("%Y-%m-%d"), "hour": local.dt.hour,
                      "price": d[need[2]].astype(float)})
    p = p.groupby(["date", "hour"], as_index=False)["price"].mean()   # autumn repeated hour
    return p[(p["date"] >= START) & (p["date"] <= END)].reset_index(drop=True)


def main():
    p = read_prices()
    OUT_PRICES.parent.mkdir(parents=True, exist_ok=True)
    p.to_csv(OUT_PRICES, index=False)
    print(f"wrote {OUT_PRICES}  ({len(p):,} hours)")

    h = pd.read_csv(R / "page_hourly_all.csv").drop(columns=["price"], errors="ignore")
    h = h.merge(p, on=["date", "hour"], how="left")
    print(f"page hours without a price: {h['price'].isna().sum()} "
          f"({', '.join(sorted(h.loc[h['price'].isna(), 'date'].unique()))})")
    h["year"] = h["date"].str[:4]
    h["le0"] = h["price"] <= 0

    # 1. per year
    yr = h.groupby("year").apply(lambda g: pd.Series({
        "mean": g["price"].mean(), "min": g["price"].min(), "max": g["price"].max(),
        "hours_le0": int(g["le0"].sum()), "hours_lt0": int((g["price"] < 0).sum()),
        "hours": int(g["price"].notna().sum()),
        "corr_net_load": g["price"].corr(g["net_actual"]),
        "corr_demand": g["price"].corr(g["load_actual"])}), include_groups=False).reset_index()
    yr.to_csv(R / "55_price_year.csv", index=False)
    print("\nper year\n" + yr.round(2).to_string(index=False))

    x = h[h["date"] >= EXT_START].copy()

    # 2. price per net-load bucket
    x["net_bucket"] = pd.cut(x["net_actual"], NET_BINS)
    nb = x.groupby("net_bucket", observed=True)["price"].agg(["mean", "median", "count"]).reset_index()
    nb["lo"] = [iv.left for iv in nb["net_bucket"]]
    nb["hi"] = [iv.right for iv in nb["net_bucket"]]
    nb["label"] = [("below 0" if iv.left < -5000 else f"{iv.left/1000:g}-{iv.right/1000:g} GW")
                   if iv.right <= 6000 else "above 6 GW" for iv in nb["net_bucket"]]
    nb = nb[["label", "lo", "hi", "mean", "median", "count"]]
    nb.to_csv(R / "55_price_by_net.csv", index=False)
    print("\nprice by net load (from April 2024)\n" + nb.round(1).to_string(index=False))

    # 3. hours <= 0 by hour of day and year
    zh = (h[h["le0"]].groupby(["year", "hour"]).size().unstack(0, fill_value=0)
          .reindex(range(24), fill_value=0))
    zh.index.name = "hour"
    zh = zh.reset_index()
    zh.to_csv(R / "55_price_zero_hour.csv", index=False)

    # 4. per month
    day = h.groupby("date").agg(price_mean=("price", "mean"), price_min=("price", "min"),
                                hours_le0=("le0", "sum")).reset_index()
    day["month"] = day["date"].str[:7]
    mo = day.groupby("month").agg(price_mean=("price_mean", "mean"),
                                  days_le0=("hours_le0", lambda s: int((s > 0).sum())),
                                  hours_le0=("hours_le0", "sum")).reset_index()
    mo.to_csv(R / "55_price_month.csv", index=False)

    # 5. forecast error when the price is <= 0
    x["err_ours"] = (x["net_actual"] - x["net_ours"]).abs()
    x["err_admie_offset"] = (x["net_actual"] - x["net_admie_bias"]).abs()
    x["err_admie"] = (x["net_actual"] - x["net_admie"]).abs()
    rows = []
    for name, g in [("price <= 0", x[x["le0"]]), ("price > 0", x[x["price"] > 0]), ("all hours", x)]:
        rows.append({"hours": name, "n": len(g), "share_of_hours": len(g) / len(x),
                     "mae_ours": g["err_ours"].mean(), "mae_admie_offset": g["err_admie_offset"].mean(),
                     "mae_admie": g["err_admie"].mean(),
                     "share_of_our_error": g["err_ours"].sum() / x["err_ours"].sum()})
    er = pd.DataFrame(rows)
    er.to_csv(R / "55_price_error.csv", index=False)
    print("\nerror (MW) by price, April 2024 - October 2026\n" + er.round(3).to_string(index=False))

    # 6. bad days vs a price <= 0
    dd = pd.read_csv(R / "page_daily_all.csv").drop(columns=["price_mean", "price_min", "hours_le0"],
                                                    errors="ignore")
    dd = dd.merge(day[["date", "price_mean", "price_min", "hours_le0"]], on="date", how="left")
    e = dd[dd["date"] >= EXT_START].copy()
    e["price_le0_day"] = e["hours_le0"] > 0
    bd = (e.groupby("bad_day")["price_le0_day"].agg(days="count", days_with_price_le0="sum")
          .reset_index())
    bd["share"] = bd["days_with_price_le0"] / bd["days"]
    bd.to_csv(R / "55_price_bad_days.csv", index=False)
    print("\nbad days vs a price <= 0 (from April 2024)\n" + bd.round(3).to_string(index=False))
    cur = e[e["cause"].astype(str).str.contains("curtailment")]
    print(f"curtailment days with an hour <= 0: {int(cur['price_le0_day'].sum())} of {len(cur)}")

    # 7. page files with prices
    h.drop(columns=["year", "le0"]).to_csv(R / "page_hourly_all.csv", index=False)
    dd["hours_le0"] = dd["hours_le0"].astype("Int64")
    dd.to_csv(R / "page_daily_all.csv", index=False)
    print("\nupdated results\\page_hourly_all.csv and results\\page_daily_all.csv with prices")


if __name__ == "__main__":
    main()
