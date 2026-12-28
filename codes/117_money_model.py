r"""
117_money_model.py  -  can a buyer save money by leaning towards the mistake that is expected to be cheap?
----------------------------------------------------------------------------------------------------------
Needs   : results\108_predictions.csv.gz, hourly table (31), day-ahead prices (55), imbalance_hourly.csv.gz (113)
Writes  : results\117_gain.csv, results\117_months.csv

THE IDEA
  114: cost = (real - bought) x (imbalance price - day-ahead price). A better forecast makes the first part small.
  Here we try to predict the SECOND part, the spread, and lean: buy 250 MW more than Model 1 says (2.5 MW for a buyer
  of 1%) when the spread is expected to be above 0, 250 MW less when below. The cost is linear, so without a limit the
  "best" lean would be endless; 250 MW is about Model 1's usual miss and was fixed before running.

ONLY WHAT IS KNOWN AT 12:00 THE DAY BEFORE
  Settlement prices come out weeks later, so training stops 21 days before each month. The day-ahead price of the
  day itself is NOT used; the one of the day before is.

LEANS, FIXED BEFORE RUNNING
  always less      : 250 MW less in every hour
  less on surplus  : 250 MW less when ADMIE forecasts a surplus, else nothing
  90-day average   : sign of the average spread of the same kind of hour (surplus or not, same hour) over 90 days
  boosting         : sign of a boosted-trees forecast of the spread, retrained every month (first month Oct 2024)
  perfect          : knows the spread. The ceiling, not a model.
RULE  A lean counts only if it saves clearly (95% day-block bootstrap) on validation AND on test 2026.
  No fees, no uplift, no effect of the buyer on prices.

Run:  python 117_money_model.py            (about a minute)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from paths import PROJECT_DIR
from common import in_period, load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
LEAN, SHARE, LAG = 250, 0.01, pd.Timedelta(days=21)
PERIODS = [("validation", ("2024-10-01", "2025-12-31")), ("val. old price rule", ("2024-10-01", "2025-07-17")),
           ("val. new price rule", ("2025-07-18", "2025-12-31")), ("test 2026", ("2026-01-01", "2026-10-31"))]


def boot(x, seed=117, n=4000):
    g = x.groupby(x.index.normalize()).agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return x.mean(), *np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5])


def main():
    pd.set_option("display.width", 200)
    P = m36.read(RESULTS / "108_predictions.csv.gz")
    h = m36.read(m36.HOURLY_FILE)
    da = load_script("116_price_driven_cuts.py").day_ahead()
    imb = m36.read(PROJECT_DIR / "data" / "imbalance" / "prepared" / "imbalance_hourly.csv.gz")["imb_price"]
    i, m1 = P.index, P["tuned C2 [Model 1]"]
    X = pd.DataFrame({"model1": m1, "correction": m1 - (h["load_fc"] - h["res_fc"]).reindex(i), "load": h["load_fc"].reindex(i),
                      "res": h["res_fc"].reindex(i), "surplus": (h["res_fc"] - h["load_fc"]).reindex(i), "hour": i.hour,
                      "weekday": i.dayofweek, "month": i.month, "da_yesterday": da.reindex(i - pd.Timedelta(days=1)).to_numpy(),
                      "da_week_ago": da.reindex(i - pd.Timedelta(days=7)).to_numpy()}, index=i)
    spread = (imb.reindex(i) - da.reindex(i))
    ok = spread.notna() & X.surplus.notna()
    X, spread, err = X[ok], spread[ok], (P["actual"] - m1)[ok]
    sur = X.surplus > 0

    avg, hgb = pd.Series(np.nan, X.index), pd.Series(np.nan, X.index)
    for m in pd.period_range("2024-10", "2026-10", freq="M"):
        now = X.index.to_period("M") == m
        past = X.index < m.start_time - LAG
        lo, hi = spread[past].quantile([0.01, 0.99])
        y = spread[past].clip(lo, hi)
        hgb[now] = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=100,
                                                 random_state=0).fit(X[past], y).predict(X[now])
        last = y[y.index >= m.start_time - LAG - pd.Timedelta(days=90)]
        kind = last.groupby([sur[last.index], last.index.hour]).mean()
        avg[now] = [kind.get((s, k), 0.0) for s, k in zip(sur[now], X.index[now].hour)]
    leans = {"always less": pd.Series(-1.0, X.index), "less on surplus": -sur.astype(float), "90-day average": np.sign(avg),
             "boosting": np.sign(hgb), "perfect": np.sign(spread)}
    rows, months = [], {}
    for name, s in leans.items():
        saved = (SHARE * LEAN * s * spread).dropna()      # EUR per hour saved against Model 1 without a lean
        months[name] = saved.groupby(saved.index.to_period("M")).mean().loc["2024-10":]
        for pn, per in PERIODS:
            x = in_period(saved, per)
            e, lo, hi = boot(x)
            c1 = in_period(SHARE * err * spread, per).mean()
            hit = in_period((s == np.sign(spread)).astype(float)[s != 0], per).mean()
            rows.append({"lean": name, "period": pn, "saved EUR/h": e, "ci_lo": lo, "ci_hi": hi, "Model 1 cost": c1,
                         "% right direction": 100 * hit, "worst month": x.groupby(x.index.to_period("M")).mean().min(),
                         "MAE with lean": in_period((err - LEAN * s).abs(), per).mean(),
                         "clear": "SAVES" if lo > 0 else "COSTS" if hi < 0 else "no"})
    R, M = pd.DataFrame(rows), pd.DataFrame(months)
    R.to_csv(RESULTS / "117_gain.csv", index=False)
    M.to_csv(RESULTS / "117_months.csv")
    print(R.round(1).to_string(index=False))
    print("\nEUR per hour saved, by month:\n" + M.round(1).to_string())
    t = in_period(pd.DataFrame({"f": hgb, "s": spread}), PERIODS[3][1]).dropna()
    print(f"\nBoosting's spread forecast on test: correlation with the real spread {t.f.corr(t.s):.2f}")


if __name__ == "__main__":
    main()
