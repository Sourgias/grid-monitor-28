r"""
124_report_checks.py  -  checks behind some sentences of the report (time zone, surplus, cost of the simple rule)
------------------------------------------------------------------------------------------------------------------
Needs   : hourly table (31), weather_hourly.csv.gz (34), results\108_, 71_, 53_predictions.csv.gz, prices (55), imbalance (113)
Writes  : results\124_checks.csv   one row per number: check, what, value

  1 TIME ZONE  ADMIE's forecast files are read as Central European Time (31). Is that right?
      a) the middle of the solar day: radiation (weather data, an independent clock) against ADMIE's renewables forecast
      b) demand in the dark hours of winter: correlation of hour-to-hour changes, forecast moved by -1, 0, +1 hours
         (-1 = the first reading, as Greek time)
      c) the share of days on which each of the three readings follows the measured net load best
  2 SURPLUS    how often does a surplus that ADMIE expects really occur, and how large is the error when it does not?
  3 GROWTH     how much of the growth of ADMIE's error (Apr-Oct 2024 -> 2026) comes from more frequent large surpluses?
  4 COST       the cost of 114 for the simple rule of 120
  5 DAYS       ADMIE and Model 1 on all days of Jan-Oct 2026, also those where Model 2 has no forecast
  6 SUN        share of the growth of measured renewables 2021 -> 2026 that falls between 08:00 and 19:00

Written after a review of the report (29 Dec 2026): nothing here chose a model.

Run:  python 124_report_checks.py            (under a minute)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

R, DATA = PROJECT_DIR / "results", PROJECT_DIR / "data"
m36 = load_script("36_admie_error_model.py")
TEST = ("2026-01-01", "2026-10-31")
OUT = []


def note(check, what, value, digits=2):
    OUT.append({"check": check, "what": what, "value": round(float(value), digits)})
    print(f"{check:10s} {what:78s} {value:10.{digits}f}")


def main():
    h = m36.read(DATA / "admie" / "prepared" / "admie_hourly.csv.gz")
    h = h[~h.index.duplicated()]
    h = h[h["load_scada"] >= 100].asfreq("h")                 # without broken measurements (118)
    w = m36.read(DATA / "weather" / "prepared" / "weather_hourly.csv.gz")
    w = w[~w.index.duplicated()]

    # 1 time zone
    for year in (2023, 2025):
        for name, s in (("radiation", w["shortwave_radiation_mean"]), ("ADMIE renewables forecast", h["res_fc"])):
            s = s[(s.index.year == year) & s.index.month.isin([5, 6, 7, 8])]
            p = s.groupby(s.index.hour).mean()
            p = (p - (0 if name == "radiation" else p.loc[1:4].mean())).clip(lower=0).loc[5:21]
            note("time zone", f"middle of the solar day, May-Aug {year}: {name}", (p * (p.index + 0.5)).sum() / p.sum())
    d = h.diff()
    dark = d.index.month.isin([11, 12, 1, 2]) & ((d.index.hour >= 19) | (d.index.hour <= 6))
    for k in (-1, 0, 1):
        note("time zone", f"demand in dark winter hours, correlation of changes, forecast moved by {k:+d} h",
             d["load_scada"][dark].corr(d["load_fc"].shift(k)[dark]))
    e = pd.DataFrame({k: (h["residual_fc"].shift(k).diff() - h["residual_actual"].diff()).abs() for k in (-1, 0, 1)})
    best = e.groupby(e.index.normalize()).mean().dropna().idxmin(axis=1)
    for year, g in best.groupby(best.index.year):
        note("time zone", f"% of days on which the reading in use fits best, {year}", 100 * (g == 0).mean(), 1)

    # 2 surplus: expected and real
    P = m36.read(R / "108_predictions.csv.gz")
    y, m1 = P["actual"], P["tuned C2 [Model 1]"]
    adm = m36.read(R / "71_predictions.csv.gz")["ADMIE published"].reindex(P.index)
    a, r = in_period(adm, TEST), in_period(y, TEST)
    exp = a < 0
    note("surplus", "hours with an expected surplus, Jan-Oct 2026", exp.sum(), 0)
    note("surplus", "of these, hours without a measured surplus", (exp & (r >= 0)).sum(), 0)
    note("surplus", "ADMIE's error when the surplus did not occur", (a - r).abs()[exp & (r >= 0)].mean(), 0)
    note("surplus", "ADMIE's error when the surplus occurred", (a - r).abs()[exp & (r < 0)].mean(), 0)

    # 3 growth of the error: change of the mix, at the errors of 2026
    err = (adm - y).abs()
    for name, cuts in (("two groups (surplus or not)", [-1e9, 0, 1e9]), ("five sizes of surplus", [-1e9, -3000, -1500, -500, 0, 1e9])):
        k = pd.cut(adm, cuts)
        z = {yr: (k[in_period(err, (f"{yr}-04-01", f"{yr}-10-31")).index], in_period(err, (f"{yr}-04-01", f"{yr}-10-31"))) for yr in (2024, 2026)}
        share = {yr: z[yr][0].value_counts(normalize=True).sort_index() for yr in z}
        mean = {yr: z[yr][1].groupby(z[yr][0], observed=False).mean() for yr in z}
        total = z[2026][1].mean() - z[2024][1].mean()
        note("growth", f"% explained by the mix of hours, {name}, errors of 2026", 100 * ((share[2026] - share[2024]) * mean[2026]).sum() / total, 0)
        if mean[2024].notna().all():
            note("growth", f"% explained by the mix of hours, {name}, errors of 2024", 100 * ((share[2026] - share[2024]) * mean[2024]).sum() / total, 0)

    # 4 cost of the simple rule
    base = m36.read(R / "53_predictions.csv.gz")
    base.columns = [c.strip() for c in base.columns]
    rule = base["ADMIE minus its usual offset"].reindex(P.index).clip(lower=-350)
    imb = m36.read(DATA / "imbalance" / "prepared" / "imbalance_hourly.csv.gz")["imb_price"]
    p = pd.read_csv(DATA / "prices" / "prepared" / "prices_hourly.csv.gz")
    p = p.set_index(pd.to_datetime(p["date"]) + pd.to_timedelta(p["hour"], unit="h"))["price"]
    gap = (imb - p).reindex(P.index)
    C = {n: (0.01 * (y - f) * gap).dropna() for n, f in (("ADMIE", adm), ("simple rule", rule), ("Model 1", m1))}
    rng = np.random.default_rng(42)
    for lab, per in (("Apr 2024 - 17 Jul 2025", ("2024-04-01", "2025-07-17")), ("18 Jul - Dec 2025", ("2025-07-18", "2025-12-31")), ("Jan - Oct 2026", TEST)):
        for n in C:
            note("cost", f"EUR per hour, {lab}: {n}", in_period(C[n], per).mean(), 1)
        x = in_period(C["Model 1"] - C["simple rule"], per)
        g = x.groupby(x.index.normalize()).agg(["sum", "size"]).to_numpy()
        i = rng.integers(0, len(g), (4000, len(g)))
        lo, hi = np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5])
        note("cost", f"Model 1 minus the simple rule, {lab}: low end (95%)", lo, 1)
        note("cost", f"Model 1 minus the simple rule, {lab}: high end (95%)", hi, 1)

    # 5 all days
    H = pd.read_csv(R / "page_hourly_all.csv")
    H = H[(H["date"] >= TEST[0]) & (H["date"] <= TEST[1])]
    note("days", "ADMIE, all days of Jan-Oct 2026", (H["net_admie"] - H["net_actual"]).abs().mean(), 0)
    note("days", "Model 1, all days of Jan-Oct 2026", (H["net_ours"] - H["net_actual"]).abs().mean(), 0)

    # 6 renewables by hour
    s = h["res_scada"]
    prof = lambda x: x.groupby(x.index.hour).mean()
    g = prof(s["2026-01-01":"2026-12-08"]) - prof(s["2021-01-01":"2021-12-31"])
    note("sun", "% of the growth of measured renewables 2021 -> 2026, 08:00-19:00", 100 * g.loc[8:18].sum() / g.sum(), 0)

    pd.DataFrame(OUT).to_csv(R / "124_checks.csv", index=False)
    print("Saved results/124_checks.csv")


if __name__ == "__main__":
    main()
