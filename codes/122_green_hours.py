r"""
122_green_hours.py  -  can a household use the grid forecast? Which HOUR and which DAY to run a flexible appliance
------------------------------------------------------------------------------------------------------------------
Needs   : results\page_hourly_all.csv (119)
Writes  : results\122_hours.csv, 122_hours_season.csv, 122_days.csv, 122_days_compare.csv

"Green" hours = the 4 hours in a row with the lowest net load (demand minus wind and solar). A plan is judged with the
MEASURED net load in the hours it chose; lower is better. The forecast is always the one known at 12:00 the day before.

PART 1  WHICH HOUR (every day, e.g. a water heater): evening 20-24, a fixed timer 11-15, the 4 best hours of ADMIE's or our
        forecast, or perfect knowledge.
PART 2  WHICH DAY (once per week, e.g. a washing machine): each day only TOMORROW's forecast is known. Run it tomorrow if its
        best 4 hours look better than what waiting is expected to give (optimal stopping; the expectation comes from the
        forecasts of the past 56 days). By Sunday it must be done. Nothing is tuned. Habit to beat: every Sunday, 11-15.
        Differences: 95% interval from resampling whole weeks.

LIMITS  The question came after we had seen all the data. Net load is national: one house changes nothing.
        Before October 2023 "our forecast" is the first version of Model 1.

Run:  python 122_green_hours.py            (a few seconds)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR

R = PROJECT_DIR / "results"
W, TIMER, EVENING, PAST = 4, 11, 20, 56
PERIODS = {"Jul 2022 - Sep 2023": ("2022-07-01", "2023-09-30"), "Apr 2024 - Dec 2025": ("2024-04-01", "2025-12-31"),
           "1 Jan - 8 Dec 2026": ("2026-01-01", "2026-12-08")}
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer"}


def daily(g):
    rows = {}
    for d, x in g.groupby("date"):
        if len(x) != 24:                                   # whole days only
            continue
        x = x.sort_values("hour")
        mean4 = lambda c: np.convolve(x[c].to_numpy(), np.ones(W) / W, "valid")
        a = mean4("net_actual")
        best = int(a.argmin())
        r = {"evening": a[EVENING], "timer": a[TIMER], "perfect": a[best], "best_start": best, "hit_timer": max(0, W - abs(TIMER - best)) / W}
        for k, c in (("admie", "net_admie"), ("ours", "net_ours")):
            f = mean4(c)
            s = int(f.argmin())
            r |= {f"fc_{k}": f[s], k: a[s], f"hit_{k}": max(0, W - abs(s - best)) / W}
        rows[d] = r
    return pd.DataFrame(rows).T.sort_index()


def weekly(D):
    def expected(past):                                    # expected[k-1] = what we can expect with k days left
        v = [past.mean()]
        for _ in range(6):
            v.append(np.minimum(past, v[-1]).mean())
        return v
    out = []
    for _, w in D.groupby(D.index.to_period("W-SUN")):
        if len(w) < 7:
            continue
        o = {"week": w.index[0], "any day, timer": w["timer"].mean(), "Sunday, timer": w["timer"].iloc[6], "perfect": w["perfect"].min()}
        for k in ("admie", "ours"):
            past = D.loc[w.index[0] - pd.Timedelta(days=PAST):w.index[0] - pd.Timedelta(days=1), f"fc_{k}"].to_numpy()
            if len(past) < PAST // 2:
                break
            v = expected(past)
            i = next(i for i in range(7) if i == 6 or w[f"fc_{k}"].iloc[i] <= v[5 - i])
            o[f"chosen day, {k}"], o[f"exact_{k}"] = w[k].iloc[i], i == int(w["perfect"].argmin())
        else:
            out.append(o)
    return pd.DataFrame(out).set_index("week")


def main():
    g = pd.read_csv(R / "page_hourly_all.csv").dropna(subset=["net_actual", "net_admie", "net_ours"])
    g["date"] = pd.to_datetime(g["date"])
    D = daily(g)

    rows = []
    for p, (a, b) in PERIODS.items():
        d = D[a:b]
        for k in ("evening", "timer", "admie", "ours", "perfect"):
            rows.append({"period": p, "days": len(d), "plan": k, "net_load": d[k].mean(),
                         "gain_vs_evening_%": 100 * (d.evening.mean() - d[k].mean()) / (d.evening.mean() - d.perfect.mean()),
                         "in_best_hours_%": 100 * d[f"hit_{k}"].mean() if f"hit_{k}" in d else np.nan,
                         "days_over_500MW_off_%": 100 * (d[k] - d.perfect > 500).mean()})
    H = pd.DataFrame(rows).round(1)
    H.to_csv(R / "122_hours.csv", index=False)
    print("PART 1 - which hour\n" + H.to_string(index=False))
    S = pd.concat([D[a:b].assign(period=p) for p, (a, b) in PERIODS.items()])
    S["season"] = [SEASON.get(m, "autumn") for m in S.index.month]
    S = S.assign(midday=100.0 * S.best_start.between(9, 13), night=100.0 * (S.best_start <= 5)).groupby(["period", "season"])[["midday", "night"]].mean().round(0)
    S.to_csv(R / "122_hours_season.csv")
    print("\nWhere the 4 best hours start: 09-13 or 00-05 (% of days)\n" + S.to_string())

    K, rows, rng = weekly(D), [], np.random.default_rng(1)
    names = ["any day, timer", "Sunday, timer", "chosen day, admie", "chosen day, ours", "perfect"]
    T = pd.DataFrame({p: K[a:b][names].mean() for p, (a, b) in PERIODS.items()}).round(0)
    T.loc["weeks"] = [len(K[a:b]) for a, b in PERIODS.values()]
    T.loc["exact best day, ours (%)"] = [round(100 * K[a:b]["exact_ours"].mean()) for a, b in PERIODS.values()]
    T.to_csv(R / "122_days.csv")
    print("\nPART 2 - which day (measured net load, MW)\n" + T.to_string())
    for p, (a, b) in PERIODS.items():
        for ref in ("Sunday, timer", "chosen day, admie"):
            d = (K[a:b]["chosen day, ours"] - K[a:b][ref]).to_numpy()
            m = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
            rows.append({"period": p, "comparison": f"chosen day, ours - {ref}", "diff": d.mean(), "ci_lo": np.percentile(m, 2.5), "ci_hi": np.percentile(m, 97.5)})
    C = pd.DataFrame(rows).round(0)
    C.to_csv(R / "122_days_compare.csv", index=False)
    print("\nNegative = our forecast is better\n" + C.to_string(index=False))


if __name__ == "__main__":
    main()
