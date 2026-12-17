r"""
85_crete_step.py  -  is there a step in ADMIE's demand / renewables error exactly on 17 Dec 2025?
-------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31), read as in 36 / 80-84
Writes  : results\85_daily_bias.csv, results\85_step_test.csv

WHY
  83-84 split ADMIE's error in dark hours (0-5h and 21-23h, no solar): from about Dec 2025 - Jan 2026 the
  renewables part (forecast - measured) rose by about 100 MW, and in 21-23h the demand part fell by
  about 80 MW. The Crete - Attica interconnection entered commercial operation on 17 Dec 2025 (ADMIE).
  If Crete entered ADMIE's forecast and ADMIE's measurement in different ways, both errors would move on
  or right after that date.

WHAT IT DOES (description only, period already seen; changes no model)
  Dark hours = local hours 0-5 and 21-23. Errors = forecast - actual:
    demand = load_fc - load_scada ; renewables = res_fc - res_scada ; net = demand - renewables
  1. Daily bias of each part in dark hours, 1 Nov 2025 - 28 Feb 2026, plus a 7-day rolling mean.
  2. Step test around several candidate dates (the Crete date 17 Dec and placebo dates):
     mean of the 30 days after minus the 30 days before, with a 90% day-block bootstrap interval.
     Placebo dates show how large a "step" appears on an ordinary day.

HOW TO READ IT (written before running)
  Crete idea gains : at 17 Dec the renewables step is clearly > 0 and the demand step clearly < 0, and
                     both are clearly larger than at the placebo dates.
  Crete idea loses : the steps at 17 Dec are no larger than at the placebo dates, or the change is
                     spread over weeks, or the jump sits on another date (e.g. 1 Jan).
  Caution: winter weather moves daily errors a lot; one month either side is short.

Run:  python 85_crete_step.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
PARTS = ["demand", "renewables", "net"]
DATES = [("1 Nov 2025 (placebo)", "2025-11-01"), ("17 Nov 2025 (placebo)", "2025-11-17"),
         ("1 Dec 2025 (placebo)", "2025-12-01"), ("17 Dec 2025 (Crete link)", "2025-12-17"),
         ("1 Jan 2026 (new year)", "2026-01-01"), ("17 Jan 2026 (placebo)", "2026-01-17"),
         ("1 Feb 2026 (placebo)", "2026-02-01")]

m36 = load_script("36_admie_error_model.py")


def step(daily, day, rng, n=2000, w=30):
    t = pd.Timestamp(day)
    before = daily[(daily.index >= t - pd.Timedelta(days=w)) & (daily.index < t)].to_numpy()
    after = daily[(daily.index >= t) & (daily.index < t + pd.Timedelta(days=w))].to_numpy()
    diffs = np.array([rng.choice(after, len(after)).mean() - rng.choice(before, len(before)).mean()
                      for _ in range(n)])
    lo, hi = np.percentile(diffs, [5, 95])
    return after.mean() - before.mean(), lo, hi


def main():
    pd.set_option("display.width", 220)
    h = m36.read(m36.HOURLY_FILE)
    h = h[(h.index >= pd.Timestamp("2025-09-01")) & (h.index < pd.Timestamp("2026-04-01"))]
    d = pd.DataFrame({"demand": h["load_fc"] - h["load_scada"],
                      "renewables": h["res_fc"] - h["res_scada"],
                      "net": h["residual_fc"] - h["residual_actual"]}).dropna()
    d = d[(d.index.hour <= 5) | (d.index.hour >= 21)]
    daily = d.groupby(pd.DatetimeIndex(d.index.date)).mean()

    # ---------------- 1. daily bias
    show = daily[(daily.index >= "2025-11-01") & (daily.index < "2026-03-01")].copy()
    for p in PARTS:
        show[f"{p} 7d"] = daily[p].rolling(7, center=True, min_periods=4).mean().reindex(show.index)
    show.to_csv(RESULTS / "85_daily_bias.csv")
    print("1. Dark hours (0-5h, 21-23h): daily bias and 7-day mean, 1 Dec 2025 - 15 Jan 2026 (MW; forecast - actual):")
    print(show[(show.index >= "2025-12-01") & (show.index < "2026-01-16")]
          [["demand", "demand 7d", "renewables", "renewables 7d", "net 7d"]].round(0).to_string())

    # ---------------- 2. step test
    rng = np.random.default_rng(85)
    rows = []
    for name, day in DATES:
        r = {"date": name}
        for p in PARTS:
            s, lo, hi = step(daily[p], day, rng)
            r[f"{p} step"], r[f"{p} 90% low"], r[f"{p} 90% high"] = s, lo, hi
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "85_step_test.csv", index=False)
    print("\n2. Step = mean of 30 days after minus 30 days before (MW), with 90% interval:")
    print(S.round(0).to_string(index=False))
    print("\nSaved results\\85_*.csv")


if __name__ == "__main__":
    main()
