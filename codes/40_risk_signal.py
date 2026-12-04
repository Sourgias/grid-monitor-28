r"""
40_risk_signal.py  -  anomaly monitor: can we tell IN ADVANCE that ADMIE's forecast will be bad?
-----------------
Needs:    data\admie\prepared\admie_hourly.csv.gz   (31)
          results\36_predictions.csv.gz             (36)
Produces: results\40_risk_daily.csv     one row per day: signals, probability, level, outcome
          results\40_risk_summary.csv   how well each signal / model finds the bad days
          plots\40_risk.png

Idea (from the "why was ADMIE wrong" analysis): on ADMIE's worst days, ADMIE expected the
weather (mostly wind) to CHANGE, and it didn't. Simply repeating recent days was unusually good
on exactly those days. So a big gap between ADMIE's forecast for tomorrow and what recently
happened is a warning sign.

Everything below is known at 12:00 of D-1 (checked publication times: ISP1 _01 at 09:20 of D-1,
SCADA of day D-2 at 06:05 of D-1):
  change_net   mean over the 24 h of |ADMIE net-load forecast(D) - actual net load(D-2)|
               (net load: rooftop solar cancels out, so forecast and measurement compare)
  change_res   same for wind & solar, night hours only (22-05h, no rooftop solar)
  res_level    ADMIE's forecast of wind & solar at night (strong wind = harder to forecast)
  recent_err   ADMIE's mean absolute error over days D-8..D-2 (bad stretches continue)

Outcome: "bad day" = ADMIE's daily mean absolute error in the worst BAD_SHARE of days. The
threshold is computed from PAST days only (expanding), so nothing from the future leaks in.

Evaluation, walk-forward by month (Jul 2022 - Sep 2023), as in 36:
  - each single signal, and a logistic regression on all of them, trained on past days only
  - AUC (0.5 = coin toss, 1 = perfect), and for the RED days (top RED_SHARE of predicted risk,
    cut-off from past days): how many bad days they catch, and how often a red day really is bad
  - levels: green / yellow / red, with ADMIE's and our error on each
  - "hedge" test: on red days, mix our forecast with the recent-days forecast (actual D-2);
    the mixing weight is chosen on Jul-Dec 2022 and checked on Jan-Sep 2023.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paths import PROJECT_DIR, ADMIE_HOURLY, PRED_36
from common import on_days, read

# ------------------------------------------------------------------ settings
HOURLY_FILE = ADMIE_HOURLY
PRED_FILE = PRED_36
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"
OURS = "ENS     | cal+ADMIE"

WF_START, WF_END = "2022-07-01", "2023-09-01"
CHOOSE = ("2022-07-01", "2022-12-31")
CONFIRM = ("2023-01-01", "2023-09-30")
BAD_SHARE = 0.10        # worst 10% of days = "bad"
RED_SHARE = 0.10        # top 10% of predicted risk = red
YELLOW_SHARE = 0.25     # next up to 25% = yellow
MIN_PAST_DAYS = 180
HEDGE_WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
N_BOOT = 2000
SEED = 42
SHOW_PLOTS = True
SIGNALS = ["change_net", "change_res", "res_level", "recent_err"]
NIGHT = [22, 23, 0, 1, 2, 3, 4, 5]



# ------------------------------------------------------------------ daily table
def build_daily():
    h = read(HOURLY_FILE)
    idx = h.index
    lag2 = lambda c: h[c].reindex(idx - pd.Timedelta(days=2)).to_numpy()
    H = pd.DataFrame(index=idx)
    H["gap_net"] = (h["residual_fc"] - lag2("residual_actual")).abs()
    H["gap_res"] = (h["res_fc"] - lag2("res_scada")).abs()
    H["res_fc"] = h["res_fc"]
    H["ae_admie"] = (h["residual_fc"] - h["residual_actual"]).abs()
    H["persist"] = lag2("residual_actual")                 # "recent days" forecast
    night = np.isin(idx.hour, NIGHT)
    day = idx.normalize()
    D = pd.DataFrame({
        "change_net": H["gap_net"].groupby(day).mean(),
        "change_res": H.loc[night, "gap_res"].groupby(day[night]).mean(),
        "res_level": H.loc[night, "res_fc"].groupby(day[night]).mean(),
        "admie_mae": H["ae_admie"].groupby(day).mean(),
        "hours": H["ae_admie"].groupby(day).count(),
    })
    D = D[D["hours"] >= 20]
    D["recent_err"] = D["admie_mae"].shift(2).rolling(7, min_periods=5).mean()   # D-8..D-2
    # bad-day threshold from past days only (expanding quantile, known at forecast time)
    D["bad_threshold"] = D["admie_mae"].shift(2).expanding(MIN_PAST_DAYS).quantile(1 - BAD_SHARE)
    D["bad"] = (D["admie_mae"] >= D["bad_threshold"]).astype(float)
    D.loc[D["bad_threshold"].isna(), "bad"] = np.nan
    return D, H


# ------------------------------------------------------------------ walk-forward risk
def walk_forward(D):
    months = pd.date_range(WF_START, WF_END, freq="MS")
    out = []
    for m in months:
        tr = (D.index < m - pd.Timedelta(days=1)) & D["bad"].notna() & D[SIGNALS].notna().all(axis=1)
        te = (D.index >= m) & (D.index < m + pd.offsets.MonthBegin(1))
        Dtr, Dte = D[tr], D[te].copy()
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        model.fit(Dtr[SIGNALS], Dtr["bad"].astype(int))
        Xte = Dte[SIGNALS].fillna(Dtr[SIGNALS].median())
        Dte["p_model"] = model.predict_proba(Xte)[:, 1]
        # cut-offs for the levels from the TRAINING days' own scores
        p_tr = model.predict_proba(Dtr[SIGNALS])[:, 1]
        red_cut, yellow_cut = np.quantile(p_tr, 1 - RED_SHARE), np.quantile(p_tr, 1 - YELLOW_SHARE)
        Dte["level"] = np.where(Dte["p_model"] >= red_cut, "red",
                                np.where(Dte["p_model"] >= yellow_cut, "yellow", "green"))
        for s in SIGNALS:                                  # single-signal red cut-offs, also from past
            Dte[f"red_{s}"] = (Dte[s] >= Dtr[s].quantile(1 - RED_SHARE)).astype(int)
        out.append(Dte)
    return pd.concat(out)


def score(R):
    ok = R["bad"].notna()
    R = R[ok]
    rows = []
    cands = {s: (R[s], R[f"red_{s}"]) for s in SIGNALS}
    cands["logistic (all signals)"] = (R["p_model"], (R["level"] == "red").astype(int))
    for name, (sc, red) in cands.items():
        sc = sc.fillna(sc.median())
        bad = R["bad"].astype(int)
        rows.append({"signal": name, "AUC": roc_auc_score(bad, sc),
                     "red_days": int(red.sum()),
                     "bad_days_caught_%": 100 * (red & bad).sum() / max(bad.sum(), 1),
                     "red_days_really_bad_%": 100 * (red & bad).sum() / max(red.sum(), 1),
                     "base_rate_bad_%": 100 * bad.mean()})
    return pd.DataFrame(rows).sort_values("AUC", ascending=False)


# ------------------------------------------------------------------ hedge test
def hedge(R, H, P, rng):
    y = P["actual"]
    ours = P[OURS]
    red_days = set(R.index[R["level"] == "red"])
    is_red = on_days(P.index, red_days)
    persist = H["persist"].reindex(P.index)

    def mae(w, period):
        f = ours.where(~is_red, (1 - w) * ours + w * persist)
        sel = (P.index >= pd.Timestamp(period[0])) & (P.index < pd.Timestamp(period[1]) + pd.Timedelta(days=1))
        return (f[sel] - y[sel]).abs().mean(), f

    choose = {w: mae(w, CHOOSE)[0] for w in HEDGE_WEIGHTS}
    best = min(choose, key=choose.get)
    _, f_best = mae(best, CONFIRM)
    sel = (P.index >= pd.Timestamp(CONFIRM[0])) & (P.index < pd.Timestamp(CONFIRM[1]) + pd.Timedelta(days=1))
    d = pd.DataFrame({"a": (f_best - y).abs(), "b": (ours - y).abs()})[sel].dropna()
    day = d.groupby(d.index.normalize()).agg(["sum", "count"])
    sa, sb, n = day[("a", "sum")].to_numpy(), day[("b", "sum")].to_numpy(), day[("a", "count")].to_numpy()
    i = rng.integers(0, len(day), size=(N_BOOT, len(day)))
    diffs = (sa[i].sum(1) - sb[i].sum(1)) / n[i].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return choose, best, d["b"].mean(), d["a"].mean(), lo, hi, f_best


# ------------------------------------------------------------------ plot
def plot(R):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    lv = ["green", "yellow", "red"]
    g = R.groupby("level")[["admie_mae", "ours_mae"]].mean().reindex(lv)
    x = np.arange(3)
    axes[0].bar(x - 0.2, g["admie_mae"], 0.4, label="ADMIE")
    axes[0].bar(x + 0.2, g["ours_mae"], 0.4, label="Ours")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{l}\n({(R['level'] == l).sum()} days)" for l in lv])
    axes[0].set_ylabel("mean absolute error (MW)")
    axes[0].set_title("Error on days flagged green / yellow / red the day before")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    ax = axes[1]
    col = R["level"].map({"green": "tab:green", "yellow": "goldenrod", "red": "tab:red"})
    ax.scatter(R["p_model"], R["admie_mae"], c=col, s=12, alpha=0.7)
    ax.set_xlabel("predicted risk (probability of a bad day)")
    ax.set_ylabel("ADMIE's actual error that day (MW)")
    ax.set_title("Risk the day before vs what happened")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "40_risk.png", dpi=130)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 200)

    D, H = build_daily()
    R = walk_forward(D)
    P = read(PRED_FILE)
    ae_ours = (P[OURS] - P["actual"]).abs()
    R["ours_mae"] = ae_ours.groupby(P.index.normalize()).mean().reindex(R.index)

    sm = score(R)
    sm.to_csv(RESULTS_DIR / "40_risk_summary.csv", index=False)
    print(f"Finding ADMIE's bad days in advance (bad = worst {100 * BAD_SHARE:.0f}%, red = top "
          f"{100 * RED_SHARE:.0f}% risk), {R.index.min().date()} -> {R.index.max().date()}:")
    print(sm.round(2).to_string(index=False))

    lv = R.groupby("level").agg(days=("admie_mae", "size"), admie_mae=("admie_mae", "mean"),
                                ours_mae=("ours_mae", "mean"),
                                share_bad=("bad", "mean")).reindex(["green", "yellow", "red"])
    print("\nBy level (decided at 12:00 the day before):")
    print(lv.round(2).to_string())

    choose, best, b, a, lo, hi, _ = hedge(R, H, P, rng)
    print("\nHedge on red days: forecast = (1-w)*ours + w*(net load 2 days earlier)")
    print("  MAE on " + f"{CHOOSE[0]}..{CHOOSE[1]} per w: " +
          ", ".join(f"w={w}: {v:.1f}" for w, v in choose.items()))
    verdict = "clearly BETTER" if hi < 0 else "clearly WORSE" if lo > 0 else "no clear difference"
    print(f"  chosen w={best}; confirm {CONFIRM[0]}..{CONFIRM[1]}: ours {b:.1f} -> hedged {a:.1f} MW, "
          f"diff 95% CI [{lo:.1f}, {hi:.1f}] -> {verdict}")

    keep = ["admie_mae", "ours_mae", "bad", "bad_threshold", "p_model", "level"] + SIGNALS
    R[keep].round(4).to_csv(RESULTS_DIR / "40_risk_daily.csv")
    plot(R)
    print("\nSaved results\\40_risk_daily.csv, results\\40_risk_summary.csv, plots\\40_risk.png")


if __name__ == "__main__":
    main()
