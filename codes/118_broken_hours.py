r"""
118_broken_hours.py  -  8 scored hours have a broken measurement: do they change any result?
---------------------------------------------------------------------------------------------
Needs   : results\108_predictions.csv.gz, 71_predictions.csv.gz, 74_predictions.csv.gz, hourly table (31), inputs of C2 (as 70)
Writes  : results\118_hours.csv, results\118_scores.csv, results\118_compare.csv

WHY
  In ADMIE's SCADA files the whole system falls to 2-8 MW of load with 0 MW of renewables on 20 Oct 2025, 18:00-23:00,
  and on 10 Jan 2026, 16:00-17:00. That is a metering or file fault, not a measurement. Script 31 only removed values
  of 0 or less, so these hours stayed in training and in the scores.
RULE    load below 100 MW together with renewables below 5 MW -> not a measurement. (Low middays, down to 21 MW of load
  with several hundred MW of renewables, are kept: there rooftop solar covers demand.)

WHAT IT DOES
  1. MAE of ADMIE, Model 1, Model 2 and the candidates with and without these hours (same predictions).
  2. Differences against Model 1 without them, 95% day-block bootstrap.
  3. Retrains tuned C2 with these hours removed from the target AND from the recent-error inputs. Because C2 changes
     a little with every retraining on another computer, it is also retrained with the old table on this computer.
  The LSTMs are not retrained here.

HOW TO READ IT (written before running)
  Everybody's MAE falls, by about 8 x 4,500 / 14,160 = 2-3 MW on validation at most. What matters is whether a
  DIFFERENCE between models or a verdict changes.

Run:  python 118_broken_hours.py            (two retrainings: about 20 minutes on two processor cores)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

RESULTS = PROJECT_DIR / "results"
m70 = load_script("70_tune_c2.py")
m53, m36 = m70.m53, m70.m36
PERIODS = [("validation", ("2024-04-01", "2025-12-31")), ("test 2026", ("2026-01-01", "2026-10-31")), ("new data", ("2026-11-01", "2026-12-08"))]
T27 = dict(learning_rate=0.08, max_iter=700, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=0.0)
M1 = "Model 1 (tuned C2)"


def broken(h):
    return (h["load_scada"] < 100) & (h["res_scada"] < 5)


def c2(drop=None):
    X, y, adm = m70.c2_inputs()                 # the recent-error inputs come from m36.HOURLY_FILE
    if drop is not None:
        y = y.mask(drop.reindex(y.index).fillna(False).astype(bool))
    m53.WF_START, m53.WF_END = "2024-04-01", "2026-12-01"
    ridge = m53.wf(X, y, adm, lambda: m70.make_pipeline(m70.StandardScaler(), m70.Ridge(alpha=100)), True)
    trees = m53.wf(X, y, adm, lambda: m70.HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **T27), False)
    return (ridge + trees) / 2


def main():
    pd.set_option("display.width", 200)
    h = m36.read(m36.HOURLY_FILE)
    b = broken(h)
    P = m36.read(RESULTS / "108_predictions.csv.gz")
    y = P.pop("actual")
    P = P.rename(columns={"tuned C2 [Model 1]": M1, "L5 + C2 [Model 2]": "Model 2 (L5 + C2)"})
    P.insert(0, "ADMIE", m36.read(RESULTS / "71_predictions.csv.gz")["ADMIE published"].reindex(P.index))
    bad = b.reindex(P.index).fillna(False).astype(bool)
    H = h.loc[b, ["load_scada", "res_scada", "load_fc", "res_fc"]].assign(scored=lambda d: d.index.isin(P.index))
    H.to_csv(RESULTS / "118_hours.csv")
    print("Broken hours:\n" + H.round(0).to_string())

    old = c2().reindex(P.index)
    clean = h.copy()
    clean.loc[b, ["load_scada", "res_scada", "residual_actual"]] = np.nan
    tmp = PROJECT_DIR / "results" / "118_tmp_hourly.csv.gz"
    clean.to_csv(tmp, compression="gzip")
    m36.HOURLY_FILE = tmp
    try:
        new = c2(drop=b).reindex(P.index)
    finally:
        tmp.unlink()
    P["C2 retrained here, old table"], P["C2 retrained here, clean table"] = old, new

    rows = []
    for k in P:
        for pn, per in PERIODS:
            e = in_period((P[k] - y).abs(), per).dropna()
            ok = ~in_period(bad, per).reindex(e.index)
            rows.append({"forecast": k, "period": pn, "all hours": e.mean(), "without broken": e[ok].mean(), "change": e[ok].mean() - e.mean()})
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "118_scores.csv", index=False)
    print("\nMAE (MW):\n" + S.round(1).to_string(index=False))

    rows = []
    good = ~bad
    pairs = [(k, M1) for k in P if k != M1 and "retrained" not in k] + [("C2 retrained here, clean table", "C2 retrained here, old table")]
    for a, c in pairs:
        for pn, per in PERIODS:
            for name, q in [("all", good | True), ("without broken", good)]:
                f = lambda s: in_period(s[q], per)
                r = m36.boot_diff(f(P[a]), f(P[c]), f(y), np.random.default_rng(36))
                rows.append({"a minus b": f"{a} - {c}", "period": pn, "hours": name, "MW": r[0], "ci_lo": r[1], "ci_hi": r[2], "verdict": r[3]})
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "118_compare.csv", index=False)
    print("\nDifferences in MAE:\n" + R.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
