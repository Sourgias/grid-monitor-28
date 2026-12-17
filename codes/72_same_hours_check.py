import numpy as np
import pandas as pd

from paths import RESULTS_DIR

PERIODS = {"validation": ("2024-04-01", "2025-12-31 23:00"),
           "test": ("2026-01-01", "2026-10-31 23:00"),
           "fresh": ("2026-11-01", "2026-12-08 23:00")}
N_BOOT = 4000


def read(name):
    return pd.read_csv(RESULTS_DIR / name, parse_dates=["timestamp_local"]).set_index("timestamp_local")


def boot(x, base, y, rng):
    e = pd.DataFrame({"a": (x - y).abs(), "b": (base - y).abs()})
    day = e.groupby(e.index.normalize()).agg(["sum", "count"])
    sa, sb, n = day[("a", "sum")].to_numpy(), day[("b", "sum")].to_numpy(), day[("a", "count")].to_numpy()
    i = rng.integers(0, len(day), size=(N_BOOT, len(day)))
    r = (sa[i].sum(1) - sb[i].sum(1)) / n[i].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    verdict = "clearly BETTER" if hi < 0 else "clearly WORSE" if lo > 0 else "no clear difference"
    return (sa.sum() - sb.sum()) / n.sum(), lo, hi, verdict


def main():
    a, b, c = read("71_predictions.csv.gz"), read("74_predictions.csv.gz"), read("88_predictions.csv.gz")
    d = pd.DataFrame({
        "ADMIE published": a["ADMIE published"],
        "C2 tuned (70)": a["C2 tuned (70)"],
        "LSTM S18 (74)": b["LSTM S18"],
        "L4 tuned (67)": a["L4 tuned (67)"],
        "L5 (71)": a["L5 average of the top settings"],
        "C2 + surplus miss 14 d (88)": c["+ surplus miss, 14 days"],
        "C2 + surplus miss 30 d (88)": c["+ surplus miss, 30 days"],
        "actual": a["actual"],
    }).dropna()
    d["blend S18 + C2"] = (d["LSTM S18 (74)"] + d["C2 tuned (70)"]) / 2
    d["blend L5 + C2"] = (d["L5 (71)"] + d["C2 tuned (70)"]) / 2
    d["blend L5 + 88 (14 d)"] = (d["L5 (71)"] + d["C2 + surplus miss 14 d (88)"]) / 2
    d["blend L5 + 88 (30 d)"] = (d["L5 (71)"] + d["C2 + surplus miss 30 d (88)"]) / 2
    d["blend S18 + 88 (14 d)"] = (d["LSTM S18 (74)"] + d["C2 + surplus miss 14 d (88)"]) / 2

    rng = np.random.default_rng(0)
    models = [k for k in d.columns if k != "actual"]
    mae, rows = {}, []
    for p, (s, e) in PERIODS.items():
        x = d.loc[s:e]
        mae[p] = {k: (x[k] - x["actual"]).abs().mean() for k in models}
        for k in models:
            if k in ("ADMIE published", "C2 tuned (70)"):
                continue
            diff, lo, hi, v = boot(x[k], x["C2 tuned (70)"], x["actual"], rng)
            rows.append({"candidate": k, "period": p, "diff vs tuned C2": diff, "ci_lo": lo, "ci_hi": hi, "verdict": v})

    mae = pd.DataFrame(mae)
    vs = pd.DataFrame(rows)
    mae.to_csv(RESULTS_DIR / "72_same_hours_mae.csv")
    vs.to_csv(RESULTS_DIR / "72_vs_c2.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"same hours: {len(d)}")
    print(mae.round(1).to_string())
    print()
    print(vs.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
