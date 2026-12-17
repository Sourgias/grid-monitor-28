r"""
83_night_split.py  -  at night (no sun), split ADMIE's net-load error into demand part and renewables part
-----------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31), read as in 36 / 80 / 81 / 82
Writes  : results\83_night_by_quarter.csv, results\83_night_by_month.csv, results\83_night_same_months.csv

WHY
  82 showed ADMIE got clearly worse on no-surplus hours in 2026 at every time of day, also at night
  (MAE 203 -> 276 MW, bias -105 -> -216, Jan-Oct). In 80 we could not split ADMIE's error into a demand
  part and a renewables part, because unmetered rooftop solar sits in both. At night there is no solar,
  so the split becomes readable: the renewables part is then mostly wind.

WHAT IT DOES (description only, period already seen; changes no model)
  Night = local hours 0-5, ALL nights (with or without surplus). Errors = forecast - actual:
    net        = net-load forecast - actual net load
    demand     = load_fc - load_scada
    renewables = res_fc - res_scada        (net = demand - renewables, checked below)
  1. Quarter by quarter, 2024 Q1 - 2026 Q4 (stops at 8 Dec): MAE and bias of each part.
  2. Month by month, 2025-2026: bias of each part, to see WHEN it changes.
  3. Jan-Oct 2025 vs Jan-Oct 2026: MAE of each part with a 90% day-block bootstrap interval of the change.

HOW TO READ IT (written before running)
  Demand forecast changed     : the demand part gets worse (bias more negative), renewables part unchanged.
  Wind forecast changed       : the renewables part gets worse (bias more positive = more wind forecast
                                than measured), demand part unchanged.
  Both / neither              : say so.
  Caution: res may include small hydro and biomass, not only wind. 2026 is test data we have already seen.

Run:  python 83_night_split.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
END = pd.Timestamp("2026-12-09")
PARTS = ["net", "demand", "renewables"]

m36 = load_script("36_admie_error_model.py")


def boot_change(a, b, n=2000, seed=83):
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
    d = d[d.index.hour <= 5]
    gap = (d.net - (d.demand - d.renewables)).abs()
    print(f"Check net = demand - renewables at night: median gap {gap.median():.1f} MW, "
          f"95th percentile {gap.quantile(.95):.1f} MW ({len(d)} night hours)\n")

    # ---------------- 1. quarter by quarter
    g = d.groupby(d.index.to_period("Q"))
    q = pd.concat({p: pd.DataFrame({"MAE": g[p].apply(lambda v: v.abs().mean()), "bias": g[p].mean()})
                   for p in PARTS}, axis=1)
    q.insert(0, "hours", g.size())
    q.to_csv(RESULTS / "83_night_by_quarter.csv")
    print("1. NIGHT (0-5h) errors by quarter (MW; forecast - actual; demand bias < 0 = demand forecast too low,")
    print("   renewables bias > 0 = more renewables forecast than measured):")
    print(q.round(0).to_string())

    # ---------------- 2. month by month, 2025-2026
    x = d[d.index >= pd.Timestamp("2025-01-01")]
    gm = x.groupby(x.index.to_period("M"))
    mth = pd.DataFrame({f"{p} bias": gm[p].mean() for p in PARTS})
    mth.insert(0, "hours", gm.size())
    mth.to_csv(RESULTS / "83_night_by_month.csv")
    print("\n2. NIGHT bias by month, 2025-2026 (MW):")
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
    S.to_csv(RESULTS / "83_night_same_months.csv", index=False)
    print("\n3. NIGHT, same months (Jan-Oct), 2025 vs 2026 (MW):")
    print(S.round(1).to_string(index=False))
    print("\nSaved results\\83_*.csv")


if __name__ == "__main__":
    main()
