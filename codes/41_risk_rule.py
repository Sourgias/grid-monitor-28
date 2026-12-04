r"""
41_risk_rule.py  -  a simple two-signal risk rule, chosen on 2022 and checked on 2023
---------------
Needs:    40_risk_signal.py (same folder: its daily table is reused)
          data\admie\prepared\admie_hourly.csv.gz, results\36_predictions.csv.gz
Produces: results\41_risk_rule_daily.csv     level per day (calm / normal / high risk)
          results\41_risk_rule_summary.csv   bad-day rate and errors per level, CHOOSE and CONFIRM
          plots\41_risk_rule.png

Why: in 40 the logistic model added the signals up and was weak (AUC ~0.6). Looking at each
signal alone, two of them work, and mostly in one direction:
  res_level   ADMIE's forecast of wind & solar at night (how windy tomorrow will be)
  recent_err  ADMIE's mean absolute error over days D-8..D-2 (a bad week)
Little wind OR a good week -> bad days are rare. Strong wind AND a bad week -> bad days pile up.
That pattern was seen on ALL days (exploration), so here it is tested properly:

Rule (known at 12:00 of D-1; every cut-off from PAST days only, expanding):
  calm       res_level <= past quantile q_low   OR  recent_err <= past quantile q_low
  high risk  res_level >= past quantile 1-q_high AND recent_err >= past quantile 1-q_high
  normal     everything else (high risk wins if both apply)
q_low and q_high are picked on Jul-Dec 2022 only (CHOOSE), then the rule is judged on
Jan-Sep 2023 (CONFIRM), which played no part in picking them. Caveat: the SHAPE of the rule
came from looking at all days, so CONFIRM is a fair check of the cut-offs, not a fully blind one.
"bad day" = ADMIE's daily error in the worst 10% of PAST days (as in 40).

Result: chosen q_low = 15%, q_high = 33%. In CONFIRM the order holds
(calm 8.6% bad days < normal 14.8% < high risk 21.9%; ADMIE error 263 < 293 < 335 MW), the
same direction as in CHOOSE, but with ~30-60 days per level most 95% intervals still include
zero: a consistent but weak signal, useful as context, not as an alarm.
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from paths import PROJECT_DIR
from common import load_script

r40 = load_script("40_risk_signal.py")

RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"
START = "2022-07-01"
CHOOSE = ("2022-07-01", "2022-12-31")
CONFIRM = ("2023-01-01", "2023-09-30")
Q_LOW_GRID = [0.15, 0.20, 0.25, 0.33]
Q_HIGH_GRID = [0.25, 0.33, 0.40, 0.50]
MIN_DAYS_LEVEL = 8          # in CHOOSE, each of calm / high risk must have at least this many days
MIN_PAST = 180
N_BOOT = 2000
SEED = 42
SHOW_PLOTS = True
LEVELS = ["calm", "normal", "high risk"]


def past_q(s, q):
    """Quantile of the values known at forecast time (up to D-2), expanding."""
    return s.shift(2).expanding(MIN_PAST).quantile(q)


def apply_rule(D, q_low, q_high):
    calm = (D["res_level"] <= past_q(D["res_level"], q_low)) | \
           (D["recent_err"] <= past_q(D["recent_err"], q_low))
    high = (D["res_level"] >= past_q(D["res_level"], 1 - q_high)) & \
           (D["recent_err"] >= past_q(D["recent_err"], 1 - q_high))
    return pd.Series(np.where(high, "high risk", np.where(calm, "calm", "normal")), index=D.index)


def period(df, p):
    return df[(df.index >= pd.Timestamp(p[0])) & (df.index <= pd.Timestamp(p[1]))]


def summarize(df):
    g = df.groupby("level").agg(days=("bad", "size"), bad_rate=("bad", "mean"),
                                admie_mae=("admie_mae", "mean"), ours_mae=("ours_mae", "mean"))
    return g.reindex(LEVELS)


def score_choice(df):
    """Separation in CHOOSE: bad-rate of high risk minus calm, if both levels are big enough."""
    s = summarize(df)
    if s["days"].fillna(0).min() < MIN_DAYS_LEVEL:
        return -np.inf
    return s.loc["high risk", "bad_rate"] - s.loc["calm", "bad_rate"]


def boot_rate_diff(df, a, b, rng):
    x = df.loc[df["level"] == a, "bad"].to_numpy()
    y = df.loc[df["level"] == b, "bad"].to_numpy()
    if len(x) < 3 or len(y) < 3:
        return np.nan, np.nan
    d = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(N_BOOT)]
    return tuple(np.percentile(d, [2.5, 97.5]))


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 200)

    D, _ = r40.build_daily()
    P = r40.read(r40.PRED_FILE)
    D["ours_mae"] = (P[r40.OURS] - P["actual"]).abs().groupby(P.index.normalize()).mean()

    # ---- choose q_low, q_high on CHOOSE only
    grid = []
    for ql in Q_LOW_GRID:
        for qh in Q_HIGH_GRID:
            lv = apply_rule(D, ql, qh)
            df = D.assign(level=lv).dropna(subset=["bad"])
            grid.append({"q_low": ql, "q_high": qh, "score": score_choice(period(df, CHOOSE))})
    grid = pd.DataFrame(grid)
    best = grid.loc[grid["score"].idxmax()]
    ql, qh = best["q_low"], best["q_high"]
    print(f"Chosen on {CHOOSE[0]}..{CHOOSE[1]}: calm = bottom {100 * ql:.0f}% of either signal, "
          f"high risk = top {100 * qh:.0f}% of both")

    D["level"] = apply_rule(D, ql, qh)
    R = D[D.index >= pd.Timestamp(START)].dropna(subset=["bad"])
    rows = []
    for name, p in (("CHOOSE", CHOOSE), ("CONFIRM", CONFIRM)):
        df = period(R, p)
        s = summarize(df)
        lo_hc, hi_hc = boot_rate_diff(df, "high risk", "calm", rng)
        lo_hn, hi_hn = boot_rate_diff(df, "high risk", "normal", rng)
        lo_cn, hi_cn = boot_rate_diff(df, "calm", "normal", rng)
        print(f"\n{name} {p[0]}..{p[1]}  (bad-day rate overall {100 * df['bad'].mean():.0f}%)")
        print(s.assign(bad_rate=lambda x: (100 * x["bad_rate"]).round(1)).round(1).to_string())
        print(f"  bad-rate difference, 95% CI (percentage points): "
              f"high risk - calm [{100 * lo_hc:.0f}, {100 * hi_hc:.0f}], "
              f"high risk - normal [{100 * lo_hn:.0f}, {100 * hi_hn:.0f}], "
              f"calm - normal [{100 * lo_cn:.0f}, {100 * hi_cn:.0f}]")
        for lvl, r in s.iterrows():
            rows.append({"period": name, "level": lvl, **r.to_dict(), "q_low": ql, "q_high": qh})
        rows.append({"period": name, "level": "CI high-calm", "bad_rate": np.nan,
                     "ci_lo": lo_hc, "ci_hi": hi_hc})
        rows.append({"period": name, "level": "CI calm-normal", "bad_rate": np.nan,
                     "ci_lo": lo_cn, "ci_hi": hi_cn})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "41_risk_rule_summary.csv", index=False)
    R[["level", "res_level", "recent_err", "admie_mae", "ours_mae", "bad"]].round(2) \
        .to_csv(RESULTS_DIR / "41_risk_rule_daily.csv")

    # ---- plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"calm": "tab:green", "normal": "tab:gray", "high risk": "tab:red"}
    for ax, (name, p) in zip(axes, (("CHOOSE", CHOOSE), ("CONFIRM", CONFIRM))):
        s = summarize(period(R, p))
        ax.bar(LEVELS, 100 * s["bad_rate"], color=[colors[l] for l in LEVELS])
        for i, l in enumerate(LEVELS):
            ax.text(i, 100 * s.loc[l, "bad_rate"] + 0.5, f"{int(s.loc[l, 'days'])} days\nADMIE {s.loc[l, 'admie_mae']:.0f} MW",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{name}: {p[0][:7]} to {p[1][:7]}")
        ax.set_ylabel("% of days that turned out bad")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Risk level decided at 12:00 the day before vs what happened")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "41_risk_rule.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    print("\nSaved results\\41_risk_rule_*.csv, plots\\41_risk_rule.png")


if __name__ == "__main__":
    main()
