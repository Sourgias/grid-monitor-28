r"""
81_admie_learning.py  -  does ADMIE "learn" deep-surplus hours over time? ADMIE's own errors only, no models
------------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31), read as in 36 / 80
Writes  : results\81_by_quarter.csv, results\81_experience.csv, results\81_same_months.csv

WHY
  80 showed ADMIE's net-load miss on surplus hours of 1,500-3,000 MW went -1,168 -> -2,006 -> -1,395 MW
  (2024 -> 2025 -> 2026). Idea (17 Dec): deep surplus was new in 2025, so ADMIE missed a lot "the first
  times" and then learned. If it learned by putting more weight on the big-miss days, it may have got
  worse on calm hours.

WHAT IT DOES (description only, period already seen; changes no model)
  Surplus = ADMIE's forecast renewables - ADMIE's forecast demand. Error = net-load forecast - actual.
  Bands: "no surplus" (surplus <= 0), "0-1500", "1500-3000", "> 3000" MW.
  1. Quarter by quarter, 2023 Q1 - 2026 Q4 (Q4 2026 stops at 8 Dec): hours, MAE and bias per band.
  2. Experience curve: days with at least 3 hours of surplus > 1,500 MW, in time order. For each, how many
     such days ADMIE had already lived through. Grouped in blocks of 25 days: mean daily MAE and bias of
     those deep hours.
  3. Same months, two years: Jan-Oct 2025 vs Jan-Oct 2026 per band (removes the season mix). Day-block
     bootstrap 90% interval of the change in MAE (2026 - 2025).

HOW TO READ IT (written before running)
  Idea holds if   : (1)/(2) the deep-band miss shrinks step by step as experience grows, AND
                    (3) "no surplus" MAE is higher in 2026 than 2025 with an interval above 0.
  Method switch   : the miss drops in ONE quarter or one block, not gradually  -> hypothesis 1.
  Calm unchanged  : interval for "no surplus" includes 0 -> "worse on calm hours" falls; "learning" may
                    still hold.
  Caution         : 2026 is test data we have already seen; this only weakens or strengthens a hypothesis.

Run:  python 81_admie_learning.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
BANDS = [("no surplus", -1e9, 0), ("0-1500", 0, 1500), ("1500-3000", 1500, 3000), ("> 3000", 3000, 1e9)]
END = pd.Timestamp("2026-12-09")

m36 = load_script("36_admie_error_model.py")


def band_of(s):
    out = pd.Series(index=s.index, dtype=object)
    for name, lo, hi in BANDS:
        out[(s > lo) & (s <= hi)] = name
    return out


def boot_change(a, b, n=2000, seed=81):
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
    h = h[(h.index >= pd.Timestamp("2023-01-01")) & (h.index < END)]
    d = pd.DataFrame({"surplus": h["res_fc"] - h["load_fc"],
                      "err": h["residual_fc"] - h["residual_actual"]}).dropna()
    d["band"] = band_of(d["surplus"])

    # ---------------- 1. quarter by quarter
    q = d.groupby([d.index.to_period("Q"), "band"]).agg(hours=("err", "size"),
                                                        MAE=("err", lambda v: v.abs().mean()),
                                                        bias=("err", "mean"))
    q.to_csv(RESULTS / "81_by_quarter.csv")
    print("1. ADMIE's net-load error by quarter and band (MW; forecast - actual):")
    for col in ["hours", "MAE", "bias"]:
        print(f"\n   {col}")
        print(q[col].unstack("band")[[b for b, _, _ in BANDS]].round(0).to_string())

    # ---------------- 2. experience curve on deep days
    deep = d[d.surplus > 1500]
    per_day = deep.groupby(deep.index.date).agg(hours=("err", "size"),
                                                MAE=("err", lambda v: v.abs().mean()), bias=("err", "mean"))
    per_day = per_day[per_day.hours >= 3]
    per_day["days seen before"] = np.arange(len(per_day))
    per_day["block"] = per_day["days seen before"] // 25
    e = per_day.reset_index(names="day").groupby("block").agg(
        first_day=("day", "min"), last_day=("day", "max"), days=("MAE", "size"),
        MAE=("MAE", "mean"), bias=("bias", "mean"))
    e.to_csv(RESULTS / "81_experience.csv")
    print("\n2. Experience curve: days with >= 3 hours of surplus > 1,500 MW, in blocks of 25 (MW):")
    print(e.round(0).to_string())

    # ---------------- 3. Jan-Oct 2025 vs Jan-Oct 2026
    rows = []
    for name, _, _ in BANDS:
        a = d[(d.band == name) & (d.index.year == 2025) & (d.index.month <= 10)]["err"]
        b = d[(d.band == name) & (d.index.year == 2026) & (d.index.month <= 10)]["err"]
        if len(a) < 24 or len(b) < 24:
            rows.append({"band": name, "hours 2025": len(a), "hours 2026": len(b)})
            continue
        lo, hi = boot_change(a, b)
        ch = b.abs().mean() - a.abs().mean()
        verdict = "worse in 2026" if lo > 0 else ("better in 2026" if hi < 0 else "not clear")
        rows.append({"band": name, "hours 2025": len(a), "hours 2026": len(b),
                     "MAE 2025": a.abs().mean(), "MAE 2026": b.abs().mean(), "change": ch,
                     "90% low": lo, "90% high": hi, "verdict": verdict,
                     "bias 2025": a.mean(), "bias 2026": b.mean()})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "81_same_months.csv", index=False)
    print("\n3. Same months (Jan-Oct), 2025 vs 2026, ADMIE only (MW):")
    print(S.round(1).to_string(index=False))
    print("\nSaved results\\81_*.csv")


if __name__ == "__main__":
    main()
