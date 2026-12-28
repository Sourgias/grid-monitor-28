r"""
112_why_2026_is_harder.py  -  did the models get worse in 2026, or did they meet more difficult hours?
------------------------------------------------------------------------------------------------------
Needs   : results\108_predictions.csv.gz (108), results\71_predictions.csv.gz (ADMIE),
          prepared hourly table (31) for the surplus
Writes  : results\112_split.csv, results\112_by_band.csv

WHAT IT DOES (description only: nothing is trained or chosen)
  Compares January-October 2025 with January-October 2026, on the hours of 89, for ADMIE, Model 1 and Model 2.
  Hours are grouped by size of ADMIE's forecast surplus: none, 0-500, 500-1,500, 1,500-3,000, > 3,000 MW.
  The change in MAE is split into:
    mix           : 2025's error in each group, with 2026's share of hours   (more difficult hours)
    no surplus    : change of the error on no-surplus hours, weighted by 2026's share
    surplus       : the same, summed over the four surplus groups             (same size of surplus)
  The three parts add up to the total change. Another order of the split would move some MW between them.
  Also printed: correlation of the monthly MAE of ADMIE with that of each model.

Run:  python 112_why_2026_is_harder.py            (a few seconds)
"""
import pandas as pd

from paths import PROJECT_DIR
from common import load_script

RESULTS = PROJECT_DIR / "results"
m36 = load_script("36_admie_error_model.py")
EDGES, LABELS = [-1e9, 0, 500, 1500, 3000, 1e9], ["no surplus", "0-500", "500-1500", "1500-3000", "> 3000"]


def main():
    pd.set_option("display.width", 200)
    P = m36.read(RESULTS / "108_predictions.csv.gz")
    y = P["actual"]
    M = {"ADMIE": m36.read(RESULTS / "71_predictions.csv.gz")["ADMIE published"].reindex(P.index),
         "Model 1": P["tuned C2 [Model 1]"], "Model 2": P["L5 + C2 [Model 2]"]}
    h = m36.read(m36.HOURLY_FILE)
    band = pd.cut((h["res_fc"] - h["load_fc"]).reindex(P.index), EDGES, labels=LABELS)
    a, b = [(P.index.year == yr) & (P.index.month <= 10) for yr in (2025, 2026)]
    split, bands = [], []
    for k, f in M.items():
        e = (f - y).abs()
        g0, g1 = [e[q].groupby(band[q], observed=False).agg(["mean", "size"]) for q in (a, b)]
        s0, s1 = g0["size"] / g0["size"].sum(), g1["size"] / g1["size"].sum()
        within = s1 * (g1["mean"] - g0["mean"])
        split.append({"forecast": k, "MAE 2025": e[a].mean(), "MAE 2026": e[b].mean(),
                      "change": e[b].mean() - e[a].mean(), "mix of hours": ((s1 - s0) * g0["mean"]).sum(),
                      "no surplus": within["no surplus"], "surplus, same size": within.drop("no surplus").sum()})
        for q in LABELS:
            bands.append({"forecast": k, "surplus": q, "hours 2025": g0.loc[q, "size"], "hours 2026": g1.loc[q, "size"],
                          "MAE 2025": g0.loc[q, "mean"], "MAE 2026": g1.loc[q, "mean"]})
    S, B = pd.DataFrame(split), pd.DataFrame(bands)
    S.to_csv(RESULTS / "112_split.csv", index=False)
    B.to_csv(RESULTS / "112_by_band.csv", index=False)
    print("January-October 2025 -> 2026, change of MAE (MW) and where it comes from:")
    print(S.round(1).to_string(index=False))
    print("\nMAE (MW) by size of the surplus:")
    print(B.round(0).to_string(index=False))
    mo = pd.DataFrame({k: (f - y).abs() for k, f in M.items()}).groupby(P.index.to_period("M")).mean()
    print(f"\nCorrelation of monthly MAE with ADMIE's ({len(mo)} months):", mo.corr()["ADMIE"].round(2).to_dict())
    print("\nSaved results\\112_*")


if __name__ == "__main__":
    main()
