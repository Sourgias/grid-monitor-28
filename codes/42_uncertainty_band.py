r"""
42_uncertainty_band.py  -  how sure is our forecast? A band around it, and hours that fall outside
----------------------
Needs:    results\36_predictions.csv.gz   (36)
          results\41_risk_rule_daily.csv  (41, optional: band width per risk level)
Produces: results\42_band_hourly.csv.gz   forecast, band, actual, outside-flag per hour
          results\42_band_summary.csv     coverage (share of hours inside the band) per period
          plots\42_band_example.png

Band: for every hour of the day, the spread of OUR forecast's past errors (actual - forecast).
  lower = forecast + past error quantile (1-LEVEL)/2, upper = forecast + quantile (1+LEVEL)/2
  - only errors from days before the forecast day (walk-forward by month, as in 36)
  - our forecast exists only from Jul 2022 (36 starts there), so for the earliest months the
    past errors are ADMIE's errors minus ADMIE's average error at that hour over the same
    window, i.e. the errors of the bias-corrected ADMIE, which is almost as accurate as ours
    (240 vs 236 MW). From Jul 2022 on, our own errors take over as they accumulate.
  - last WINDOW_DAYS of errors, so the band follows the season
  - on "high risk" days (41) the band is widened by k = (mean |error| on past high-risk days)
    / (mean |error| on all past days), pooled over hours so there are enough such days
    (USE_RISK = True)
A good 90% band should contain about 90% of the actual hours: we check that on 2022 and 2023.

Monitor after the fact: an hour is "outside" when the actual net load falls outside the band;
a day is "unusual" when at least UNUSUAL_HOURS of its hours are outside. Such days are worth a
look: a weather surprise, an event, or broken data (like the December 2021 file).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from paths import PROJECT_DIR, ADMIE_HOURLY, PRED_36
from common import read

# ------------------------------------------------------------------ settings
PRED_FILE = PRED_36
HOURLY_FILE = ADMIE_HOURLY
RISK_FILE = PROJECT_DIR / "results" / "41_risk_rule_daily.csv"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"
OURS = "ENS     | cal+ADMIE"
WF_START, WF_END = "2022-07-01", "2023-09-01"
PERIODS = {"Jul-Dec 2022": ("2022-07-01", "2022-12-31"), "Jan-Sep 2023": ("2023-01-01", "2023-09-30"),
           "all": ("2022-07-01", "2023-09-30")}
LEVEL = 0.90                # 90% band
WINDOW_DAYS = 365           # past errors used
MIN_ERRORS = 60             # per hour of day (and per risk group)
USE_RISK = True
UNUSUAL_HOURS = 6
EXAMPLE_DAY = "2023-06-08"
SHOW_PLOTS = True



def build():
    P = read(PRED_FILE)
    H = read(HOURLY_FILE)
    f, y = P[OURS], P["actual"]
    err_ours = y - f                                       # positive = actual above forecast
    err_admie = (H["residual_actual"] - H["residual_fc"]).dropna()
    day = P.index.normalize()
    risk = pd.Series("normal", index=P.index)
    if USE_RISK and RISK_FILE.exists():
        lv = read(RISK_FILE)["level"]
        risk = pd.Series(lv.reindex(day).fillna("normal").to_numpy(), index=P.index)
    elif USE_RISK:
        print(f"  ({RISK_FILE.name} not found: one band for all days)")
    qlo, qhi = (1 - LEVEL) / 2, (1 + LEVEL) / 2
    widen = []
    lo = pd.Series(np.nan, index=P.index)
    hi = pd.Series(np.nan, index=P.index)
    # the full-history errors are known for the training months; only past months are used
    for m in pd.date_range(WF_START, WF_END, freq="MS"):
        te = (P.index >= m) & (P.index < m + pd.offsets.MonthBegin(1))
        w0 = m - pd.Timedelta(days=WINDOW_DAYS)
        # past errors: bias-corrected ADMIE before our forecasts start, ours afterwards
        ea = err_admie[(err_admie.index >= w0) & (err_admie.index < pd.Timestamp(WF_START))]
        ea = ea - ea.groupby(ea.index.hour).transform("mean")
        eo = err_ours[(err_ours.index >= max(w0, pd.Timestamp(WF_START))) & (err_ours.index < m)].dropna()
        err = pd.concat([ea, eo])
        err_risk = pd.Series(risk.reindex(err.index).fillna("normal").to_numpy(), index=err.index)
        if USE_RISK and RISK_FILE.exists():
            lv_all = read(RISK_FILE)["level"]
            err_risk = pd.Series(lv_all.reindex(err.index.normalize()).fillna("normal").to_numpy(), index=err.index)
        # widen the band on high-risk days: how much larger were past errors on such days
        # (pooled over all hours, so there are enough of them)?
        k = 1.0
        hr_mask = (err_risk == "high risk").to_numpy()
        if USE_RISK and hr_mask.sum() >= MIN_ERRORS:
            k = max(1.0, err[hr_mask].abs().mean() / err.abs().mean())
        widen.append((m, k))
        for hr in range(24):
            for grp in (["high risk", "other"] if USE_RISK else ["all"]):
                g_te = te & (P.index.hour == hr)
                g_past = (err.index.hour == hr)
                if grp == "high risk":
                    g_te &= (risk == "high risk").to_numpy()
                elif grp == "other":
                    g_te &= (risk != "high risk").to_numpy()
                    g_past &= (err_risk != "high risk").to_numpy()
                if not g_te.any() or g_past.sum() < 10:
                    continue
                e = err[g_past]
                med = e.median()
                kk = k if grp == "high risk" else 1.0
                lo[g_te] = f[g_te] + med + kk * (e.quantile(qlo) - med)
                hi[g_te] = f[g_te] + med + kk * (e.quantile(qhi) - med)
    B = pd.DataFrame({"forecast": f, "band_lo": lo, "band_hi": hi, "actual": y,
                      "admie": P["ADMIE published"], "risk": risk})
    B = B[B.index >= pd.Timestamp(WF_START)]
    B.attrs["widen"] = widen
    B["outside"] = ((B["actual"] < B["band_lo"]) | (B["actual"] > B["band_hi"])).astype(int)
    B.loc[B["band_lo"].isna() | B["actual"].isna(), "outside"] = np.nan
    return B


def summary(B):
    rows = []
    day_out = B["outside"].groupby(B.index.normalize()).sum()
    for name, (a, b) in PERIODS.items():
        s = B[(B.index >= a) & (B.index < pd.Timestamp(b) + pd.Timedelta(days=1))]
        d = day_out[(day_out.index >= a) & (day_out.index <= b)]
        row = {"period": name, "hours": int(s["outside"].notna().sum()),
               "coverage_%": 100 * (1 - s["outside"].mean()),
               "mean_band_width_MW": (s["band_hi"] - s["band_lo"]).mean(),
               "unusual_days": int((d >= UNUSUAL_HOURS).sum()), "days": len(d)}
        for r in ["normal", "calm", "high risk"]:
            sr = s[s["risk"] == r]
            if len(sr):
                row[f"coverage_%_{r}"] = 100 * (1 - sr["outside"].mean())
                row[f"band_width_{r}"] = (sr["band_hi"] - sr["band_lo"]).mean()
        rows.append(row)
    return pd.DataFrame(rows), day_out


def plot_example(B):
    d = B[B.index.normalize() == pd.Timestamp(EXAMPLE_DAY)]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    h = d.index.hour
    ax.fill_between(h, d["band_lo"], d["band_hi"], alpha=0.2, label=f"{100 * LEVEL:.0f}% band")
    ax.plot(h, d["forecast"], lw=2, label="our forecast")
    ax.plot(h, d["admie"], lw=1, ls="--", label="ADMIE")
    ax.plot(h, d["actual"], "k", lw=2, label="actual")
    out = d[d["outside"] == 1]
    ax.scatter(out.index.hour, out["actual"], color="tab:red", zorder=5, label="outside the band")
    ax.set_title(f"{EXAMPLE_DAY}: forecast with band (risk: {d['risk'].iloc[0]})")
    ax.set_xlabel("hour")
    ax.set_ylabel("net load (MW)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "42_band_example.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    B = build()
    sm, day_out = summary(B)
    B.round(1).to_csv(RESULTS_DIR / "42_band_hourly.csv.gz", compression="gzip")
    sm.to_csv(RESULTS_DIR / "42_band_summary.csv", index=False)
    print(f"{100 * LEVEL:.0f}% band from the past {WINDOW_DAYS} days of errors, per hour of day"
          f"{' and risk level' if USE_RISK else ''}:")
    print(sm.round(1).to_string(index=False))
    print(f"  (a good band covers ~{100 * LEVEL:.0f}% of hours)")
    if B.attrs.get("widen"):
        print("  high-risk widening factor per month: " +
              ", ".join(f"{m:%b %y} {k:.2f}" for m, k in B.attrs["widen"]))
    worst = day_out.sort_values(ascending=False).head(10)
    print("\nMost unusual days (hours outside the band, of 24):")
    print(", ".join(f"{d.date()} ({int(n)})" for d, n in worst.items()))
    plot_example(B)
    print("\nSaved results\\42_band_hourly.csv.gz, results\\42_band_summary.csv, plots\\42_band_example.png")


if __name__ == "__main__":
    main()
