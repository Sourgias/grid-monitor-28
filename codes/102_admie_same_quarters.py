r"""
102_admie_same_quarters.py  -  was 2025 the odd year on deep surplus hours? ADMIE's own errors only, no models
---------------------------------------------------------------------------------------------------------------
Needs   : data\admie\prepared hourly table (31), read as in 36 / 81
Writes  : results\102_same_quarters.csv, results\102_q1_q3.csv

WHY
  81 said ADMIE's miss in the 1,500-3,000 MW surplus band fell from 2,029 MW (Jan-Oct 2025) to 1,435
  (Jan-Oct 2026). Its quarterly table hints that 2025 may be the odd year: in Q2 the band MAE was
  1,698 (2024), 2,695 (2025) and 1,815 (2026). If so, "ADMIE improved in 2026" is wrong; ADMIE got worse
  in 2025 and went back to normal. 81 never compared 2026 with 2024.

WHAT IT DOES (description only, periods already seen; changes no model)
  Surplus = ADMIE's forecast renewables - ADMIE's forecast demand. Error = net-load forecast - actual.
  Bands as in 81: "no surplus", "0-1500", "1500-3000", "> 3000" MW.
  1. Same quarter, three years: Q1, Q2 and Q3 of 2024, 2025 and 2026, per band: hours, mean surplus,
     MAE and bias. Then the change in MAE for 2025-2024, 2026-2025 and 2026-2024, each with a 90%
     day-block bootstrap interval (as in 81).
  2. Q1-Q3 together (Jan-Sep), same three pairs per band. Q4 is left out: Q4 2026 is cut at 8 Dec.
  A pair is tested only if both sides have at least 24 hours on at least 5 days; otherwise "too few".
  Mean surplus is shown because the mix inside a band can differ between years (more hours near
  3,000 MW means a bigger miss even with the same skill).

HOW TO READ IT (written before running)
  2025 odd     : in the deep bands, 2026-2024 is "not clear" while 2025-2024 is "worse" and 2026-2025 is
                 "better"  -> ADMIE got worse in 2025 and went back; the 2026 "improvement" is a return.
  2026 better  : 2026-2024 is "better" too  -> ADMIE did improve in 2026, beyond undoing 2025.
  Too few      : 2024 has few deep hours (5 in Q1, 58 in Q2, 0 in Q3 in band 1500-3000), so many 2024
                 pairs may be "too few" or have wide intervals. Then the question stays open.
  Caution      : all three years are already seen; this only weakens or strengthens a hypothesis.

Run:  python 102_admie_same_quarters.py
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
BANDS = [("no surplus", -1e9, 0), ("0-1500", 0, 1500), ("1500-3000", 1500, 3000), ("> 3000", 3000, 1e9)]
YEARS = [2024, 2025, 2026]
PAIRS = [(2024, 2025), (2025, 2026), (2024, 2026)]
MIN_HOURS, MIN_DAYS = 24, 5
END = pd.Timestamp("2026-12-09")

m36 = load_script("36_admie_error_model.py")


def band_of(s):
    out = pd.Series(index=s.index, dtype=object)
    for name, lo, hi in BANDS:
        out[(s > lo) & (s <= hi)] = name
    return out


def boot_change(a, b, n=2000, seed=102):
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


def enough(e):
    return len(e) >= MIN_HOURS and len(set(e.index.date)) >= MIN_DAYS


def compare(groups, label):
    """groups: {year: DataFrame of that year's hours in one band and period}. One row per pair."""
    rows = []
    for y0, y1 in PAIRS:
        a, b = groups[y0]["err"], groups[y1]["err"]
        row = {"period": label, "pair": f"{y1}-{y0}", f"hours {y0}": len(a), f"hours {y1}": len(b)}
        if not (enough(a) and enough(b)):
            row["verdict"] = "too few"
            rows.append(row)
            continue
        lo, hi = boot_change(a, b)
        row.update({"MAE change": b.abs().mean() - a.abs().mean(), "90% low": lo, "90% high": hi,
                    "verdict": f"worse in {y1}" if lo > 0 else (f"better in {y1}" if hi < 0 else "not clear")})
        rows.append(row)
    return rows


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    h = m36.read(m36.HOURLY_FILE)
    h = h[(h.index >= pd.Timestamp("2024-01-01")) & (h.index < END)]
    d = pd.DataFrame({"surplus": h["res_fc"] - h["load_fc"],
                      "err": h["residual_fc"] - h["residual_actual"]}).dropna()
    d["band"] = band_of(d["surplus"])
    d["year"], d["quarter"] = d.index.year, d.index.quarter

    # ---------------- 1. same quarter, three years
    levels, changes = [], []
    for q in [1, 2, 3]:
        for name, _, _ in BANDS:
            groups = {y: d[(d.year == y) & (d.quarter == q) & (d.band == name)] for y in YEARS}
            for y in YEARS:
                g = groups[y]
                levels.append({"quarter": f"Q{q}", "band": name, "year": y, "hours": len(g),
                               "mean surplus": g["surplus"].mean(), "MAE": g["err"].abs().mean(),
                               "bias": g["err"].mean()})
            for r in compare(groups, f"Q{q}"):
                changes.append({"band": name, **r})
    L = pd.DataFrame(levels)
    C = pd.DataFrame(changes)
    L.merge(C, how="outer", left_on=["quarter", "band"], right_on=["period", "band"]) \
        .to_csv(RESULTS / "102_same_quarters.csv", index=False)

    print("1a. ADMIE's error by quarter, band and year (MW; forecast - actual):")
    for col in ["hours", "mean surplus", "MAE", "bias"]:
        print(f"\n   {col}")
        print(L.pivot_table(index=["band", "quarter"], columns="year", values=col)
              .reindex([b for b, _, _ in BANDS], level=0).round(0).to_string())
    print("\n1b. Change in MAE between years, same quarter (90% day-block bootstrap):")
    print(C.round(1).to_string(index=False))

    # ---------------- 2. Q1-Q3 together
    rows = []
    for name, _, _ in BANDS:
        groups = {y: d[(d.year == y) & (d.quarter <= 3) & (d.band == name)] for y in YEARS}
        for r in compare(groups, "Q1-Q3"):
            rows.append({"band": name, **r,
                         **{f"MAE {y}": groups[y]["err"].abs().mean() for y in YEARS},
                         **{f"mean surplus {y}": groups[y]["surplus"].mean() for y in YEARS}})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "102_q1_q3.csv", index=False)
    print("\n2. Q1-Q3 (Jan-Sep) together, change in MAE between years (90% day-block bootstrap):")
    print(S.round(1).to_string(index=False))
    print("\nSaved results\\102_*.csv")


if __name__ == "__main__":
    main()
