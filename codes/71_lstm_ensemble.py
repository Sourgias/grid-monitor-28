import argparse

import numpy as np
import pandas as pd
import torch

from common import in_period, load_script

m36 = load_script("36_admie_error_model.py")
m59 = load_script("59_lstm_plus.py")
m67 = load_script("67_lstm_tune.py")

RESULTS = m59.RESULTS
CHOOSE, CONFIRM = m59.CHOOSE, m59.CONFIRM
CHOOSE_TOL_MW = m59.CHOOSE_TOL_MW
FRESH_START = "2026-11-01"
C2T = "C2 tuned (70)"
L4 = "L4 tuned (67)"
L5 = "L5 average of the top settings"
BLOCKS = {"night": range(0, 7), "morning": range(7, 11), "midday": range(11, 17), "evening": range(17, 24)}
MEMBERS_FILE = RESULTS / "71_members.csv.gz"


def blend_blocks(a, b, y):
    out = pd.Series(index=a.index, dtype=float)
    for hours in BLOCKS.values():
        cur = a.index.hour.isin(list(hours))
        out[cur] = m59.blend_monthly(a[cur], b[cur], y[cur])
    return out


def main():
    ap = argparse.ArgumentParser(description="average of the best lstm settings of 67, blended with the tuned c2 of 70.")
    ap.add_argument("--top", type=int, default=5, help="how many of the best settings of the 67 search to average")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per setting")
    ap.add_argument("--fresh-end", default="2026-12-08", help="last day of the fresh test")
    args = ap.parse_args()
    torch.set_num_threads(2)

    S = pd.read_csv(RESULTS / "67_search.csv").sort_values("MAE")
    rng = np.random.default_rng(0)
    configs = [dict(m67.DEFAULT)] + [m67.sample(rng) for _ in range(int(S["trial"].max()))]
    top = [int(t) for t in S["trial"].head(args.top)]
    for t in top:
        row = S[S["trial"] == t].iloc[0]
        assert all(np.isclose(row[k], configs[t][k]) for k in ("hidden", "layers", "dropout", "lr", "batch", "wd"))

    y, adm, Xs = m59.build_inputs()
    D = m59.to_days(Xs["c2"], y, adm)
    p67 = pd.read_csv(RESULTS / "67_predictions.csv.gz", index_col=0, parse_dates=True)
    p70 = pd.read_csv(RESULTS / "70_predictions.csv.gz", index_col=0, parse_dates=True)

    M = pd.read_csv(MEMBERS_FILE, index_col=0, parse_dates=True) if MEMBERS_FILE.exists() else pd.DataFrame()
    best67 = pd.read_csv(RESULTS / "67_recheck.csv", index_col=0).filter(regex=r"^T\d+$", axis=0)["MAE"].idxmin()
    if best67 not in M:
        M[best67] = p67["L4 tuned"]
    print(f"settings {['T' + str(t) for t in top]}, {args.seeds} seeds each, device {m67.DEVICE}")
    for t in top:
        name = f"T{t}"
        if name in M:
            print(f"  {name}: already done")
            continue
        f = m67.walk(D, adm, configs[t], m67.months(CHOOSE[0], args.fresh_end), args.seeds, name)
        M = pd.concat([M, f.rename(name)], axis=1) if len(M) else f.rename(name).to_frame()
        M.to_csv(MEMBERS_FILE, compression="gzip")
    names = [f"T{t}" for t in top]

    P = pd.DataFrame({"ADMIE published": adm, "C2 (53)": p70["C2 (current settings)"], C2T: p70["C2 tuned"],
                      L4: p67["L4 tuned"], L5: M[names].mean(axis=1, skipna=False)})
    P = P[(P.index >= pd.Timestamp(CHOOSE[0])) & (P.index < pd.Timestamp(args.fresh_end) + pd.Timedelta(days=1))].dropna()
    yy = y.reindex(P.index)
    P, yy = P[yy.notna()], yy[yy.notna()]
    P["Blend 50/50: L4 + C2 tuned"] = (P[L4] + P[C2T]) / 2
    P["Blend 50/50: L5 + C2 tuned"] = (P[L5] + P[C2T]) / 2
    P["Blend, monthly weight: L5 + C2 tuned"] = m59.blend_monthly(P[L5], P[C2T], yy)
    P["Blend, weight per month and time of day: L5 + C2 tuned"] = blend_blocks(P[L5], P[C2T], yy)
    P = P.dropna()
    yy = yy.reindex(P.index)
    P.assign(actual=yy).to_csv(RESULTS / "71_predictions.csv.gz", compression="gzip")

    new = [L5] + [c for c in P if c.startswith("Blend") and "L5" in c]
    periods = [("CHOOSE", CHOOSE), ("CONFIRM", CONFIRM), ("FRESH", (FRESH_START, args.fresh_end))]
    pd.set_option("display.width", 220)
    for name, per in periods:
        tb = m59.table(P, yy, per)
        tb.to_csv(RESULTS / f"71_{name.lower()}.csv")
        print(f"\n{name} {per[0]} -> {per[1]} ({int(tb['hours'].iloc[0])} hours, the same for all):")
        print(tb.round(2).to_string())
        if name == "CHOOSE":
            pick = min(new, key=lambda k: tb.loc[k, "MAE"])
            gain = tb.loc[C2T, "MAE"] - tb.loc[pick, "MAE"]
            if gain <= CHOOSE_TOL_MW:
                print(f"  best new forecast: {pick}, {gain:.2f} MW better than {C2T}: not more than {CHOOSE_TOL_MW} MW -> keep {C2T}")
                pick = C2T
            print(f"  -> PICKED: {pick}")

    rng = np.random.default_rng(42)
    pairs = [(c, C2T) for c in new] + [(L5, L4)]
    out = []
    for a, b in pairs:
        for name, per in periods:
            d, lo, hi, v = m36.boot_diff(in_period(P[a], per), in_period(P[b], per), in_period(yy, per), rng)
            out.append({"comparison": f"{a} vs {b}", "period": name, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(out)
    C.to_csv(RESULTS / "71_compare.csv", index=False)
    print("\ndifferences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))
    print("\nsaved results/71_*.csv, results/71_members.csv.gz and results/71_predictions.csv.gz")


if __name__ == "__main__":
    main()
