r"""
120_simple_rule.py  -  how much of Model 1's gain does a two-line rule give? + demand and renewables by hour and season
------------------------------------------------------------------------------------------------------------------------
Needs   : results\53_, 108_predictions.csv.gz, results\page_scores.csv, page_split.csv (119), hourly table (31)
Writes  : results\120_floor.csv, 120_scores.csv, 120_compare.csv, 120_bias_by_year.csv, results\page_patterns.csv
          and adds the row "rule" to results\page_scores.csv and page_split.csv (run it after 119)

THE RULE   forecast = the larger of (ADMIE minus its usual offset) and FLOOR
  The offset is ADMIE's mean error per hour of day, learned on earlier months only (36). FLOOR is one number.

HOW FAIR IS IT
  FLOOR is picked on VALIDATION (Apr 2024 - Dec 2025) only, as Model 1's settings. But the IDEA of a floor came after we
  had seen 2026 (a review of the project, 29 Dec 2026), so this is a benchmark that had some hindsight, not a new model.

PATTERNS   mean grid-metered demand and wind + solar per hour of day, season and calendar year, 2021 - 8 Dec 2026.
  Winter = January, February and December of the same year. Hours without both measurements are left out.

Run:  python 120_simple_rule.py            (a few seconds)
"""
import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

R = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
PERIODS = {"val": ("2024-04-01", "2025-12-31"), "test": ("2026-01-01", "2026-10-31"), "new": ("2026-11-01", "2026-12-08")}
FLOORS = range(-3000, 1001, 50)
M1, M2 = "tuned C2 [Model 1]", "L5 + C2 [Model 2]"


def block_ci(d, days, n=4000):
    """95% interval of the mean, resampling blocks of whole days."""
    g = d.groupby(d.index.normalize()).agg(["sum", "size"]).to_numpy()
    rng, k = np.random.default_rng(42), int(np.ceil(len(g) / days))
    start = rng.integers(0, len(g) - days + 1, (n, k))
    i = (start[:, :, None] + np.arange(days)).reshape(n, -1)[:, :len(g)]
    return np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5])


def main():
    P = m36.read(R / "108_predictions.csv.gz")
    base = m36.read(R / "53_predictions.csv.gz")
    base.columns = [c.strip() for c in base.columns]
    h = m36.read(PROJECT_DIR / "data" / "admie" / "prepared" / "admie_hourly.csv.gz")
    h = h[~h.index.duplicated()]
    y, adm, off = P["actual"], h["residual_fc"].reindex(P.index), base["ADMIE minus its usual offset"].reindex(P.index)
    assert off.notna().all() and adm.notna().all(), "the rule needs the same hours as 108"
    mae = lambda f, p: (in_period(f, PERIODS[p]) - in_period(y, PERIODS[p])).abs().mean()

    F = pd.DataFrame([{"floor": f, **{p: mae(off.clip(lower=f), p) for p in PERIODS}} for f in FLOORS])
    F.round(1).to_csv(R / "120_floor.csv", index=False)
    floor = int(F.loc[F["val"].idxmin(), "floor"])                          # validation only
    rule = off.clip(lower=floor)
    X = {"ADMIE published": adm, "ADMIE minus its usual offset": off, f"simple rule: offset + floor {floor} MW": rule, "Model 1": P[M1], "Model 2": P[M2]}
    S = pd.DataFrame({k: {p: mae(f, p) for p in PERIODS} for k, f in X.items()}).T
    S.round(1).to_csv(R / "120_scores.csv")
    print(f"Hours {len(P):,}. Floor picked on validation: {floor} MW\n\nMAE (MW)\n" + S.round(1).to_string())

    rows = []
    for a, fa in (("Model 1", P[M1]), ("Model 2", P[M2])):
        for p in PERIODS:
            d = in_period((fa - y).abs() - (rule - y).abs(), PERIODS[p]).dropna()
            for days in (1, 7):
                lo, hi = block_ci(d, days)
                rows.append({"comparison": f"{a} - simple rule", "period": p, "blocks of days": days, "diff": d.mean(), "ci_lo": lo, "ci_hi": hi})
    C = pd.DataFrame(rows).round(1)
    C.to_csv(R / "120_compare.csv", index=False)
    print("\nNegative = the model is better than the rule\n" + C.to_string(index=False))

    # does ADMIE's miss at the SAME surplus change over the years, and how did Model 1 follow it?
    z = pd.DataFrame({"y": P.index.year, "adm": adm, "a": adm - y, "m": P[M1] - y})
    z = z[z.index <= "2026-10-31 23:00"]
    z["surplus"] = pd.cut(-z["adm"], [0, 1500, 3000, 1e9], labels=["0-1500", "1500-3000", "> 3000"])
    B = z.dropna(subset=["surplus"]).groupby(["surplus", "y"], observed=True).agg(hours=("a", "size"), bias_ADMIE=("a", "mean"), bias_Model1=("m", "mean")).round(0).reset_index()
    B.to_csv(R / "120_bias_by_year.csv", index=False)
    print("\nMean forecast minus actual (MW; negative = too low)\n" + B.to_string(index=False))

    # the page: one more row in two small tables
    s = pd.read_csv(R / "page_scores.csv").query("id != 'rule'")
    a, r = s.set_index("id").loc["admie"], S.loc[f"simple rule: offset + floor {floor} MW"]
    row = {"id": "rule", "forecast": "Simple rule", **{p: r[p] for p in PERIODS}, **{f"{p}_less": 100 * (1 - r[p] / S.loc["ADMIE published", p]) for p in PERIODS}}
    assert all(abs(a[p] - S.loc["ADMIE published", p]) < 0.06 for p in PERIODS), "other hours than page_scores"
    pd.concat([s, pd.DataFrame([row])]).round(1).to_csv(R / "page_scores.csv", index=False)
    e, sur = in_period((rule - y).abs(), PERIODS["test"]), in_period(adm, PERIODS["test"]) < 0
    q = pd.read_csv(R / "page_split.csv").query("id != 'rule'")
    pd.concat([q, pd.DataFrame([{"id": "rule", "ordinary": e[~sur].mean(), "surplus": e[sur].mean(), "all": e.mean()}])]).round(1).to_csv(R / "page_split.csv", index=False)

    g = h.loc[:"2026-12-08 23:00", ["load_scada", "res_scada"]].dropna()
    g = g[~((g["load_scada"] < 100) & (g["res_scada"] < 5))]                # the broken hours of 118
    season = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer"}
    g = g.assign(year=g.index.year, season=[season.get(m, "Autumn") for m in g.index.month], hour=g.index.hour)
    T = g.groupby(["year", "season", "hour"]).agg(demand=("load_scada", "mean"), renewables=("res_scada", "mean"), days=("load_scada", "size")).round(0).astype(int).reset_index()
    T.to_csv(R / "page_patterns.csv", index=False)
    n = T.groupby("year")["season"].nunique()
    print(f"\npage_patterns.csv: {len(T)} rows, years {T.year.min()}-{T.year.max()}, seasons per year {n.to_dict()}, last hour {g.index.max()}")
    print(T[(T.hour == 13)].pivot(index="year", columns="season", values=["demand", "renewables"]).to_string())
    k = g.assign(over=g["res_scada"] > g["load_scada"]).groupby("year")["over"].agg(["mean", "sum"])
    print("\nHours with measured wind + solar above measured demand (share, hours)\n" + k.round(4).to_string())
    print("Share of demand covered by wind + solar (%)\n" + (100 * g.groupby("year")["res_scada"].sum() / g.groupby("year")["load_scada"].sum()).round(1).to_string())


if __name__ == "__main__":
    main()
