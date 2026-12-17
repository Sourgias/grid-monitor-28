r"""
82_calm_hours_by_time.py  -  ADMIE's error on no-surplus hours, by time of day. ADMIE's own errors only, no models
----------------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31), read as in 36 / 80 / 81
Writes  : results\82_by_quarter_time.csv, results\82_same_months.csv

WHY
  81 showed ADMIE's MAE on no-surplus hours went 291 -> 362 MW (Jan-Oct 2025 -> 2026), mostly in Q1-Q2
  2026, with bias -109 -> -246. Question (17 Dec): is this about the sun, or about demand?
  The sun is only up in daytime, so a solar cause should show at midday and not at night.

WHAT IT DOES (description only, period already seen; changes no model)
  No-surplus hours = ADMIE's forecast renewables <= ADMIE's forecast demand. Error = net-load forecast - actual.
  Time of day (local hour): night 0-5, morning 6-9, midday 10-16, evening 17-23.
  1. Quarter by quarter, 2025 Q1 - 2026 Q4 (Q4 2026 stops at 8 Dec): hours, MAE and bias per time of day.
  2. Jan-Oct 2025 vs Jan-Oct 2026 per time of day, with a 90% day-block bootstrap interval of the change in MAE.

HOW TO READ IT (written before running)
  Solar cause  : the change sits at midday (and maybe morning), night unchanged (interval includes 0).
  Demand cause : night and evening change about as much as midday.
  Caution      : 2026 is test data we have already seen; this only weakens or strengthens a hypothesis.

Run:  python 82_calm_hours_by_time.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
END = pd.Timestamp("2026-12-09")
TIMES = [("night 0-5", 0, 5), ("morning 6-9", 6, 9), ("midday 10-16", 10, 16), ("evening 17-23", 17, 23)]

m36 = load_script("36_admie_error_model.py")


def time_of(hours):
    out = pd.Series(index=hours.index, dtype=object)
    for name, lo, hi in TIMES:
        out[(hours >= lo) & (hours <= hi)] = name
    return out


def boot_change(a, b, n=2000, seed=82):
    """90% day-block bootstrap interval of mean|err| in b minus a (a, b: Series of hourly errors)."""
    rng = np.random.default_rng(seed)
    da = a.abs().groupby(a.index.date).agg(["sum", "size"]).to_numpy()
    db = b.abs().groupby(b.index.date).agg(["sum", "size"]).to_numpy()
    diffs = np.empty(n)
    for i in range(n):
        xa = da[rng.integers(0, len(da), len(da))]
        xb = db[rng.integers(0, len(db), len(db))]
        diffs[i] = xb[:, 0].sum() / xb[:, 1].sum() - xa[:, 0].sum() / xa[:, 1].sum()
    return np.percentile(diffs, [5, 95])


def main():
    pd.set_option("display.width", 220)
    h = m36.read(m36.HOURLY_FILE)
    h = h[(h.index >= pd.Timestamp("2025-01-01")) & (h.index < END)]
    d = pd.DataFrame({"surplus": h["res_fc"] - h["load_fc"],
                      "err": h["residual_fc"] - h["residual_actual"]}).dropna()
    d = d[d.surplus <= 0].copy()
    d["time"] = time_of(pd.Series(d.index.hour, index=d.index))
    order = [t for t, _, _ in TIMES]

    # ---------------- 1. quarter by quarter
    q = d.groupby([d.index.to_period("Q"), "time"]).agg(hours=("err", "size"),
                                                        MAE=("err", lambda v: v.abs().mean()),
                                                        bias=("err", "mean"))
    q.to_csv(RESULTS / "82_by_quarter_time.csv")
    print("1. ADMIE's net-load error on NO-SURPLUS hours, by quarter and time of day (MW; forecast - actual):")
    for col in ["hours", "MAE", "bias"]:
        print(f"\n   {col}")
        print(q[col].unstack("time")[order].round(0).to_string())

    # ---------------- 2. Jan-Oct 2025 vs Jan-Oct 2026
    rows = []
    for name in order + ["all no-surplus"]:
        x = d if name == "all no-surplus" else d[d.time == name]
        a = x[(x.index.year == 2025) & (x.index.month <= 10)]["err"]
        b = x[(x.index.year == 2026) & (x.index.month <= 10)]["err"]
        lo, hi = boot_change(a, b)
        verdict = "worse in 2026" if lo > 0 else ("better in 2026" if hi < 0 else "not clear")
        rows.append({"time of day": name, "hours 2025": len(a), "hours 2026": len(b),
                     "MAE 2025": a.abs().mean(), "MAE 2026": b.abs().mean(),
                     "change": b.abs().mean() - a.abs().mean(), "90% low": lo, "90% high": hi,
                     "verdict": verdict, "bias 2025": a.mean(), "bias 2026": b.mean()})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "82_same_months.csv", index=False)
    print("\n2. No-surplus hours, same months (Jan-Oct), 2025 vs 2026, ADMIE only (MW):")
    print(S.round(1).to_string(index=False))
    print("\nSaved results\\82_*.csv")


if __name__ == "__main__":
    main()
