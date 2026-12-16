r"""
61_committee.py  -  a committee of experts: each forecast gets a say where it has been good
------------------------------------------------------------------------------------------------------
Needs   : results\53_predictions.csv.gz (53), results\60_predictions.csv.gz (60),
          optionally results\59_predictions.csv.gz (59, the LSTM: used only if it covers the whole test),
          data\admie\prepared\admie_features.csv.gz (33, for the day types)
Writes  : results\61_validation.csv, results\61_test.csv, results\61_fresh.csv, results\61_compare.csv,
          results\61_weights.csv, results\61_predictions.csv.gz

IDEA
  The experts make different mistakes on different kinds of hours: C2 is best on curtailment middays,
  similar days and the LSTM help on ordinary hours. So the hours are split into types ("regimes"),
  each known at 12:00 on the day before:
    day type       working day | day off (weekend or public holiday)
    part of day    night 00-06 | morning 07-10 | midday 11-15 | evening 16-23
    surplus        ADMIE expects more wind & solar than demand | not          (only in the finer split)
  For every month, each regime's weights come from how the experts did in that regime in the months
  before it only. Retrains nothing: it reads the saved forecasts of 53, 59 and 60.

THE CANDIDATES (all chosen on VALIDATION)
  rule     best expert : the expert with the lowest past error in the regime, alone
           1/MAE       : weights proportional to 1 / past MAE (Bates & Granger style)
           1/MAE^4     : the same, sharper: the best experts get most of the weight
           C2 + partner: C2 with the one expert that blended best with it in the regime, weight from a grid
  split    one regime (all hours together, as a control) | day type x part of day (8) | x surplus (16)
  A regime with fewer than MIN_HOURS past hours uses the next coarser split.

THE RULE
  VALIDATION = July 2024 - December 2025 (the first three months only build up history).
  TEST       = January - October 2026 (already looked at for 53-60).
  FRESH      = 1 November - 8 December 2026: kept for testing only. It was used once before, to judge
               C2 against the similar-days blend of 60; nothing here is chosen on it.
  The committee replaces C2 only if it wins on VALIDATION by more than TOL_MW; the day-block bootstrap
  of 36 says whether a difference is real. (Called CHOOSE / CONFIRM in scripts 53-59.)

Run:  python 61_committee.py
"""

import itertools
import warnings

import numpy as np
import pandas as pd

from paths import PROJECT_DIR, ADMIE_FEATURES
from common import in_period, load_script, read

warnings.filterwarnings("ignore")

START = "2024-04-01"
VALIDATION = ("2024-07-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
FRESH = ("2026-11-01", "2026-12-08")
TOL_MW = 2.0
MIN_HISTORY_MONTHS = 3
MIN_HOURS = 150
WEIGHT_GRID = np.round(np.arange(0, 1.0001, 0.1), 1)
RESULTS = PROJECT_DIR / "results"
C2 = "C2"

m36 = load_script("36_admie_error_model.py")


# ------------------------------------------------------------------ the experts and the regimes
def load_experts():
    p53 = pd.read_csv(RESULTS / "53_predictions.csv.gz", index_col=0, parse_dates=True)
    p60 = pd.read_csv(RESULTS / "60_predictions.csv.gz", index_col=0, parse_dates=True)
    E = pd.DataFrame({
        C2: p53["C2 + curtailment + weather"],
        "C0": p53["C0 baseline (= 36)"],
        "C1": p53["C1 + curtailment hints"],
        "C3": p53["C3 + curtailment, last 2 years"],
        "ADMIE minus offset": p53["ADMIE minus its usual offset"],
        "Similar days": p60["Analog ensemble (picked on validation)"],
    })
    if "C4 + curtailment, XGBoost" in p53:
        E["C4"] = p53["C4 + curtailment, XGBoost"]
    f59 = RESULTS / "59_predictions.csv.gz"
    if f59.exists():
        p59 = pd.read_csv(f59, index_col=0, parse_dates=True)
        if p59.index.max() >= pd.Timestamp(FRESH[1]) + pd.Timedelta(hours=23):
            E["LSTM L2"] = p59["L2 = L1 + C2 inputs"]
        else:
            print(f"LSTM left out: 59_predictions ends {p59.index.max().date()}, before the end of the test "
                  f"(run: python 59_lstm_plus.py --fresh-end {FRESH[1]})")
    E = E[E.index >= pd.Timestamp(START)].dropna()
    y = p53["actual"].reindex(E.index)
    keep = y.notna()
    return E[keep], y[keep]


def regimes(idx):
    t = read(ADMIE_FEATURES).reindex(idx)
    off = ((t["weekend"] == 1) | (t["holiday"] == 1)).map({True: "day off", False: "working day"})
    h = idx.hour
    part = np.select([h <= 6, h <= 10, h <= 15], ["night", "morning", "midday"], "evening")
    surplus = np.where(t["admie_res"] > t["admie_load"], "surplus", "no surplus")
    G1 = off.to_numpy() + " / " + part
    return {"one regime": pd.Series("all", idx), "day type x part of day": pd.Series(G1, idx),
            "x surplus": pd.Series(G1 + " / " + surplus, idx)}


# ------------------------------------------------------------------ one committee, month by month
def committee(E, y, split, coarser, rule):
    """Forecast for each month from the months before it; returns the forecast and the weights used."""
    month = E.index.to_period("M")
    out = pd.Series(np.nan, E.index)
    wrows = []
    experts = list(E.columns)
    for m in month.unique():
        past = month < m
        if pd.Index(month[past]).nunique() < MIN_HISTORY_MONTHS:
            continue
        cur = month == m
        for reg in pd.unique(split[cur]):
            here = cur & (split == reg).to_numpy()
            hist = past & (split == reg).to_numpy()
            if hist.sum() < MIN_HOURS and coarser is not None:   # too few past hours: the coarser split decides
                creg = coarser[here].iloc[0]
                hist = past & (coarser == creg).to_numpy()
            Ep, yp = E[hist], y[hist]
            mae = Ep.sub(yp, axis=0).abs().mean()
            if rule == "best expert":
                w = pd.Series(0.0, experts)
                w[mae.idxmin()] = 1.0
            elif rule.startswith("1/MAE"):
                p = 4 if rule.endswith("^4") else 1
                w = (1 / mae) ** p
                w = w / w.sum()
            else:                                                 # C2 + partner
                best = (np.inf, None, 1.0)
                for other in experts:
                    if other == C2:
                        continue
                    for a in WEIGHT_GRID:
                        e = (a * Ep[C2] + (1 - a) * Ep[other] - yp).abs().mean()
                        if e < best[0]:
                            best = (e, other, a)
                w = pd.Series(0.0, experts)
                w[C2] = best[2]
                if best[1] is not None:
                    w[best[1]] += 1 - best[2]
            out[here] = E[here].to_numpy() @ w[experts].to_numpy()
            wrows.append({"month": str(m), "regime": reg, **w.round(3).to_dict()})
    return out, pd.DataFrame(wrows)


# ------------------------------------------------------------------ scoring
def metrics(f, y):
    d = pd.DataFrame({"f": f, "y": y}).dropna()
    e = d["f"] - d["y"]
    return {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "Bias": e.mean(), "hours": len(d)}


def table(P, y, period):
    return pd.DataFrame({k: metrics(in_period(P[k], period), in_period(y, period)) for k in P}).T


def main():
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    E, y = load_experts()
    print(f"experts: {', '.join(E.columns)}; {len(E)} hours, {E.index.min().date()} -> {E.index.max().date()}")
    S = regimes(E.index)
    coarser = {"one regime": None, "day type x part of day": S["one regime"],
               "x surplus": S["day type x part of day"]}

    rules = ["best expert", "1/MAE", "1/MAE^4", "C2 + partner"]
    P, W, rows = {}, {}, []
    for split_name, rule in itertools.product(S, rules):
        name = f"{rule} | {split_name}"
        P[name], W[name] = committee(E, y, S[split_name], coarser[split_name], rule)
        e = (in_period(P[name], VALIDATION) - in_period(y, VALIDATION)).abs().mean()
        rows.append({"committee": name, "MAE_validation": e})
        print(f"  {name:<40} MAE on validation {e:6.1f}")
    Pdf = pd.DataFrame({C2: E[C2], "ADMIE minus offset": E["ADMIE minus offset"], **P}).dropna()
    yy = y.reindex(Pdf.index)

    va = table(Pdf, yy, VALIDATION)
    va.to_csv(RESULTS / "61_validation.csv")
    best = va.drop([C2, "ADMIE minus offset"])["MAE"].idxmin()
    gain = va.loc[C2, "MAE"] - va.loc[best, "MAE"]
    print(f"\n1. VALIDATION {VALIDATION[0]} -> {VALIDATION[1]} ({int(va['hours'].iloc[0])} hours, the same for all):")
    print(va.sort_values("MAE").round(1).to_string())
    pick = best if gain > TOL_MW else C2
    print(f"  best committee: {best}, {gain:+.1f} MW better than C2 -> PICKED: {pick}")
    W[best].to_csv(RESULTS / "61_weights.csv", index=False)

    show = [C2, "ADMIE minus offset", best]
    te = table(Pdf[show], yy, TEST)
    te.to_csv(RESULTS / "61_test.csv")
    print(f"\n2. TEST {TEST[0]} -> {TEST[1]} (already seen: not blind):")
    print(te.round(1).to_string())
    fr = table(Pdf[show], yy, FRESH)
    fr.to_csv(RESULTS / "61_fresh.csv")
    print(f"\n3. FRESH {FRESH[0]} -> {FRESH[1]} (kept for testing; used once before, for C2 vs the 60 blend):")
    print(fr.round(1).to_string())

    rng = np.random.default_rng(42)
    rows = []
    for pname, p in [("VALIDATION", VALIDATION), ("TEST", TEST), ("FRESH", FRESH)]:
        d, lo, hi, v = m36.boot_diff(in_period(Pdf[best], p), in_period(Pdf[C2], p), in_period(yy, p), rng)
        rows.append({"comparison": f"{best} vs {C2}", "period": pname, "diff": d, "ci_lo": lo, "ci_hi": hi,
                     "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "61_compare.csv", index=False)
    print("\nDifferences in MAE (committee minus C2; negative = committee is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))

    # who gets the say where: the last month's weights of the best committee, by regime
    last = W[best][W[best]["month"] == W[best]["month"].max()].set_index("regime").drop(columns="month")
    print(f"\nWeights of '{best}' in {W[best]['month'].max()}, by regime (experts with any weight):")
    print(last.loc[:, (last > 0).any()].round(2).to_string())
    Pdf.assign(actual=yy).to_csv(RESULTS / "61_predictions.csv.gz", compression="gzip")
    print("\nSaved results\\61_*.csv and results\\61_predictions.csv.gz")


if __name__ == "__main__":
    main()
