r"""
84_late_evening_split.py  -  late evening 21-23h (dark all year), split ADMIE's net-load error into demand part and renewables part
-----------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31), read as in 36 / 80 / 81 / 82
Writes  : results\84_evening_by_quarter.csv, results\84_evening_by_month.csv, results\84_evening_same_months.csv

WHY
  83 split ADMIE's error at night (0-5h, no sun): the demand part did not change 2025 -> 2026, the
  renewables part got clearly worse. But at night few people are awake. Question (17 Dec): maybe daytime
  consumption grew and ADMIE missed it. Midday cannot be split (rooftop solar). Local hours 21-23 are dark
  all year in Greece, even in June, and consumption is still high, so the split is readable there too.

WHAT IT DOES (description only, period already seen; changes no model)
  Late evening = local hours 21-23, ALL days (with or without surplus). Errors = forecast - actual:
    net        = net-load forecast - actual net load
    demand     = load_fc - load_scada
    renewables = res_fc - res_scada        (net = demand - renewables, checked below)
  1. Quarter by quarter, 2024 Q1 - 2026 Q4 (stops at 8 Dec): MAE and bias of each part.
  2. Month by month, 2025-2026: bias of each part, to see WHEN it changes.
  3. Jan-Oct 2025 vs Jan-Oct 2026: MAE of each part with a 90% day-block bootstrap interval of the change.

HOW TO READ IT (written before running)
  Demand forecast changed     : (supports the daytime-consumption idea) the demand part gets worse (bias more negative), renewables part unchanged.
  Wind forecast changed       : the renewables part gets worse (bias more positive = more wind forecast
                                than measured), demand part unchanged.
  Both / neither              : say so.
  Caution: res may include small hydro and biomass, not only wind. 2026 is test data we have already seen.

Run:  python 84_late_evening_split.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
END = pd.Timestamp("2026-12-09")
PARTS = ["net", "demand", "renewables"]

m36 = load_script("36_admie_error_model.py")


def boot_change(a, b, n=2000, seed=84):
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
    h = h[(h.index >= pd.Timestamp("2024-01-01")) & (h.index < END)]
    d = pd.DataFrame({
        "net": h["residual_fc"] - h["residual_actual"],
        "demand": h["load_fc"] - h["load_scada"],
        "renewables": h["res_fc"] - h["res_scada"],
    }).dropna()
    d = d[d.index.hour >= 21]
    gap = (d.net - (d.demand - d.renewables)).abs()
    print(f"Check net = demand - renewables in late evening: median gap {gap.median():.1f} MW, "
          f"95th percentile {gap.quantile(.95):.1f} MW ({len(d)} late-evening hours)\n")

    # ---------------- 1. quarter by quarter
    g = d.groupby(d.index.to_period("Q"))
    q = pd.concat({p: pd.DataFrame({"MAE": g[p].apply(lambda v: v.abs().mean()), "bias": g[p].mean()})
                   for p in PARTS}, axis=1)
    q.insert(0, "hours", g.size())
    q.to_csv(RESULTS / "84_evening_by_quarter.csv")
    print("1. LATE EVENING (21-23h) errors by quarter (MW; forecast - actual; demand bias < 0 = demand forecast too low,")
    print("   renewables bias > 0 = more renewables forecast than measured):")
    print(q.round(0).to_string())

    # ---------------- 2. month by month, 2025-2026
    x = d[d.index >= pd.Timestamp("2025-01-01")]
    gm = x.groupby(x.index.to_period("M"))
    mth = pd.DataFrame({f"{p} bias": gm[p].mean() for p in PARTS})
    mth.insert(0, "hours", gm.size())
    mth.to_csv(RESULTS / "84_evening_by_month.csv")
    print("\n2. LATE EVENING bias by month, 2025-2026 (MW):")
    print(mth.round(0).to_string())

    # ---------------- 3. Jan-Oct 2025 vs Jan-Oct 2026
    rows = []
    a_all = d[(d.index.year == 2025) & (d.index.month <= 10)]
    b_all = d[(d.index.year == 2026) & (d.index.month <= 10)]
    for p in PARTS:
        a, b = a_all[p], b_all[p]
        lo, hi = boot_change(a, b)
        verdict = "worse in 2026" if lo > 0 else ("better in 2026" if hi < 0 else "not clear")
        rows.append({"part": p, "hours 2025": len(a), "hours 2026": len(b),
                     "MAE 2025": a.abs().mean(), "MAE 2026": b.abs().mean(),
                     "change": b.abs().mean() - a.abs().mean(), "90% low": lo, "90% high": hi,
                     "verdict": verdict, "bias 2025": a.mean(), "bias 2026": b.mean()})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "84_evening_same_months.csv", index=False)
    print("\n3. LATE EVENING, same months (Jan-Oct), 2025 vs 2026 (MW):")
    print(S.round(1).to_string(index=False))
    print("\nSaved results\\84_*.csv")


if __name__ == "__main__":
    main()
