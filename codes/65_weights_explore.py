r"""
65_weights_explore.py  -  do tuned weights for similar days generalise, and can a richer weighting do better?
------------------------------------------------------------------------------------------------------
Needs   : what 64 needs (60's data, results\60_grid.csv, results\53_predictions.csv.gz)
Writes  : results\65_split.csv, results\65_stability.csv, results\65_stability_weights.csv,
          results\65_hours_weights.csv, results\65_members.csv, results\65_final.csv, results\65_compare.csv

WHY
  64 tuned the condition weights on the whole VALIDATION period and scored them on that same period,
  so its -5 MW there is optimistic by construction. It then won on TEST (-15.9) and lost on FRESH (+11.8,
  not clear). Before trying richer weights we need to know whether tuning weights generalises at all.

PARTS (all inside VALIDATION = Apr 2024 - Dec 2025; TEST and FRESH are only scored in part 5)
  1 split      tune on Apr-Dec 2024, score on 2025; and tune on 2025, score on Apr-Dec 2024.
               Same coordinate descent as 64 (values 0, 0.5, 1, 2, 4; keep a change only if it gains 0.5 MW).
  2 stability  repeat the tuning on random halves of the validation MONTHS (--repeats, default 12) and score
               on the other half: how often do tuned weights beat equal weights on months they did not see,
               and do the same weights come back each time?
  3 hours      two weight sets, one for the solar hours 09-17 and one for the rest of the day (20 weights),
               checked the same way as part 1.
  4 members    instead of the plain median of the N similar days, a median weighted by 1/distance
               (closer days count more), with N = 25 and N = 50, equal weights.
  1b post-hoc  only ADMIE's net load forecast at x4 (added AFTER seeing part 2, where it came back in 11 of 12
               runs; chosen on validation only, but after looking, so treat it as a lead, not a result).
  5 final      every variant that passed its check, tuned on all of VALIDATION, scored on TEST and FRESH
               next to equal weights and C2, with the day-block bootstrap of 36.

RULES, SET BEFORE RUNNING (not changed after seeing results)
  - A weighting "generalises" only if it beats equal weights on BOTH held-out halves of part 1
    (or, for part 4, on both halves without any tuning).
  - Part 2 counts as support only if tuned beats equal on held-out months in at least 9 of 12 repeats.
  - Nothing here can replace C2 by itself: similar days alone are 11-40 MW behind C2. A weighting that
    generalises is a candidate input for 63 (similar days as an input to C2), which must then pass the
    2 MW rule on its own.

Run:  python 65_weights_explore.py --fresh-end 2026-12-08            (about 30 minutes)
      python 65_weights_explore.py --parts 1 4 --fresh-end 2026-12-08  (a few minutes)
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

warnings.filterwarnings("ignore")

RESULTS = PROJECT_DIR / "results"
VALIDATION = ("2024-04-01", "2025-12-31")
HALF_A = ("2024-04-01", "2024-12-31")
HALF_B = ("2025-01-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
WEIGHT_VALUES = [0.0, 0.5, 1.0, 2.0, 4.0]
MIN_GAIN_MW = 0.5
PASSES = 3
SOLAR_HOURS = list(range(9, 18))          # 09:00-17:00, where curtailment and solar errors live
C2_COL = "C2 + curtailment + weather"

m64 = load_script("64_analog_weights.py")
m60, m36 = m64.m60, m64.m36
GROUPS = m64.GROUPS


# ------------------------------------------------------------------ the analog search with richer weights
def forecast(D, W, n, same, arch, first, last, members="median"):
    """60's search. W: one weight per column (p,) or per hour and column (24, p).
    members: "median" (as 60/64) or "idw" (median weighted by 1 / distance)."""
    W = np.broadcast_to(np.asarray(W, float), (24, D["Zs"].shape[2]))
    keep = W.max(axis=0) > 0
    Z = D["Zs"][:, :, keep] * W[:, keep]
    mids, idx = [], []
    target = np.flatnonzero((D["days"] >= pd.Timestamp(first)) & (D["days"] <= pd.Timestamp(last)) & D["ok_fc"])
    for t in target:
        d = D["days"][t]
        arc = D["ok_arch"] & (D["days"] <= d - pd.Timedelta(days=2))
        if arch:
            arc &= D["days"] > d - pd.Timedelta(days=arch)
        if same:
            arc &= D["off"] == D["off"][t]
        a = np.flatnonzero(arc)
        if len(a) < max(n, m60.MIN_ARCHIVE // (3 if same else 1)):
            continue
        sq = (Z[a] - Z[t]) ** 2
        win = sq.copy()
        win[:, 1:] += sq[:, :-1]
        win[:, :-1] += sq[:, 1:]
        dist = np.sqrt(win).sum(axis=2)                       # (archive days, 24)
        best = np.argpartition(dist, n - 1, axis=0)[:n]
        g = D["gap"][a][best, np.arange(24)]                  # (n, 24)
        if members == "median":
            mids.append(D["adm"][t] + np.median(g, axis=0))
        else:
            w = 1.0 / (dist[best, np.arange(24)] + 1e-6)
            o = np.argsort(g, axis=0)
            gs, ws = np.take_along_axis(g, o, 0), np.take_along_axis(w, o, 0)
            cw = np.cumsum(ws, 0) / ws.sum(0)
            k = (cw >= 0.5).argmax(0)
            mids.append(D["adm"][t] + gs[k, np.arange(24)])
        idx.append(D["stamps"][t])
    return pd.Series(np.concatenate(mids), pd.DatetimeIndex(np.concatenate([i.to_numpy() for i in idx])))


# ------------------------------------------------------------------ tuning
def descend(score, start, names, log=None, tag=""):
    """64's coordinate descent over the parameters `names` of the dict `start`."""
    p = dict(start)
    for pas in range(PASSES):
        changed = False
        for k in names:
            cur = score(p)
            best_v, best_e = p[k], cur
            for v in WEIGHT_VALUES:
                if v == p[k]:
                    continue
                e = score({**p, k: v})
                if e < best_e - MIN_GAIN_MW:
                    best_v, best_e = v, e
            if best_v != p[k]:
                if log is not None:
                    log.append({"run": tag, "pass": pas + 1, "change": f"{k}: {p[k]:g} -> {best_v:g}",
                                "MAE_tuning": best_e})
                p[k] = best_v
                changed = True
        if not changed:
            break
    return p


def main():
    ap = argparse.ArgumentParser(description="Explore tuned weights for the similar-days method.")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    ap.add_argument("--parts", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--repeats", type=int, default=12)
    args = ap.parse_args()
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    last = args.fresh_end or TEST[1]
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(42)

    m60.PREDICTORS = {"all": sorted({c for v in GROUPS.values() for c in v})}
    y, adm, D = m60.build()
    Zs = D["Z"] / D["sd"]
    D["Zs"] = np.where(np.isfinite(Zs), Zs, 0.0)
    cols = D["cols"]
    n, same, arch, name60 = m64.settings_from_60()
    print(f"settings from 60: N={n}, {'same day type' if same else 'any day'}, "
          f"{'last 2 years' if arch else 'all past days'}")
    gidx = {g: [cols.index(c) for c in cs] for g, cs in GROUPS.items()}
    solar = np.isin(np.arange(24), SOLAR_HOURS)

    def W_flat(p):
        w = np.zeros(len(cols))
        for g, v in p.items():
            w[gidx[g]] = v
        return w

    def W_hours(p):
        w = np.zeros((24, len(cols)))
        for key, v in p.items():
            g, part = key.rsplit(" | ", 1)
            rows = solar if part == "solar hours" else ~solar
            w[np.ix_(rows, gidx[g])] = v
        return w

    # forecasts over all of VALIDATION, cached; a score is the MAE on a set of months
    yv = in_period(y, VALIDATION)
    fc_cache = {}

    def fc_val(Wkey, W, members="median", nn=n):
        key = (Wkey, members, nn)
        if key not in fc_cache:
            fc_cache[key] = forecast(D, W, nn, same, arch, *VALIDATION, members=members)
        return fc_cache[key]

    def mae_on(f, months):
        e = (f - yv).dropna()
        e = e[e.index.to_period("M").isin(months)]
        return e.abs().mean()

    vmonths = pd.period_range(VALIDATION[0], VALIDATION[1], freq="M")
    months_A = pd.period_range(HALF_A[0], HALF_A[1], freq="M")
    months_B = pd.period_range(HALF_B[0], HALF_B[1], freq="M")

    def scorer(builder, months):
        def s(p):
            key = tuple(sorted(p.items()))
            if not any(v > 0 for v in p.values()):
                return np.inf
            return mae_on(fc_val(key, builder(p)), months)
        return s

    def heldout_diff(f_new, f_old, months):
        e = pd.DataFrame({"a": f_new, "b": f_old}).dropna()
        e = e[e.index.to_period("M").isin(months)]
        return m36.boot_diff(e["a"], e["b"], yv.reindex(e.index), rng)

    eq_flat = {g: 1.0 for g in GROUPS}
    eq_hours = {f"{g} | {part}": 1.0 for g in GROUPS for part in ("solar hours", "other hours")}
    f_equal = fc_val(tuple(sorted(eq_flat.items())), W_flat(eq_flat))
    log, passed = [], {}
    t0 = time.time()

    # ---------------------------------------------------------- 1 + 3: tune on one half, score on the other
    def split_check(label, builder, start, names):
        rows = []
        for tune_m, test_m, tn, hn in [(months_A, months_B, "Apr-Dec 2024", "2025"),
                                       (months_B, months_A, "2025", "Apr-Dec 2024")]:
            p = descend(scorer(builder, tune_m), start, names, log, f"{label}, tuned on {tn}")
            f = fc_val(tuple(sorted(p.items())), builder(p))
            d, lo, hi, v = heldout_diff(f, f_equal, test_m)
            rows.append({"variant": label, "tuned_on": tn, "scored_on": hn,
                         "MAE_equal": mae_on(f_equal, test_m), "MAE_tuned": mae_on(f, test_m),
                         "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v,
                         "weights": "; ".join(f"{k}={v:g}" for k, v in p.items() if v != 1.0) or "all 1"})
            print(f"  {label:<22} tuned on {tn:<13} scored on {hn:<13} equal {rows[-1]['MAE_equal']:6.1f}  "
                  f"tuned {rows[-1]['MAE_tuned']:6.1f}  diff {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]  "
                  f"({time.time() - t0:4.0f} s)")
        ok = all(r["diff"] < 0 for r in rows)
        print(f"  -> {label}: {'beats' if ok else 'does NOT beat'} equal weights on both held-out halves")
        return rows, ok

    split_rows = []
    if 1 in args.parts:
        print("\n1. Flat weights (as 64): tune on one half of VALIDATION, score on the other")
        r, passed["tuned weights (64)"] = split_check("tuned weights (64)", W_flat, eq_flat, list(GROUPS))
        split_rows += r
    if 3 in args.parts:
        print("\n3. Separate weights for solar hours (09-17) and the rest")
        r, passed["weights by part of day"] = split_check("weights by part of day", W_hours, eq_hours,
                                                          list(eq_hours))
        split_rows += r
    if split_rows:
        pd.DataFrame(split_rows).to_csv(RESULTS / "65_split.csv", index=False)

    # ---------------------------------------------------------- 2: random halves of the months
    if 2 in args.parts:
        print(f"\n2. Stability: tune on a random half of the {len(vmonths)} validation months, "
              f"score on the other half ({args.repeats} repeats)")
        srng = np.random.default_rng(7)
        rows, wrows = [], []
        for r in range(args.repeats):
            pick = srng.permutation(len(vmonths))
            tune_m, test_m = vmonths[np.sort(pick[: len(vmonths) // 2])], vmonths[np.sort(pick[len(vmonths) // 2:])]
            p = descend(scorer(W_flat, tune_m), eq_flat, list(GROUPS))
            f = fc_val(tuple(sorted(p.items())), W_flat(p))
            d = mae_on(f, test_m) - mae_on(f_equal, test_m)
            rows.append({"repeat": r + 1, "tuning_months": " ".join(str(m) for m in tune_m),
                         "MAE_equal_heldout": mae_on(f_equal, test_m), "MAE_tuned_heldout": mae_on(f, test_m),
                         "diff": d})
            wrows.append({"repeat": r + 1, **p})
            print(f"  repeat {r + 1:2d}: held-out diff {d:+5.1f} MW   "
                  f"{'; '.join(f'{k}={v:g}' for k, v in p.items() if v != 1.0) or 'all 1'}   "
                  f"({time.time() - t0:4.0f} s)")
        S, SW = pd.DataFrame(rows), pd.DataFrame(wrows)
        S.to_csv(RESULTS / "65_stability.csv", index=False)
        SW.to_csv(RESULTS / "65_stability_weights.csv", index=False)
        wins = int((S["diff"] < 0).sum())
        print(f"  tuned beat equal on held-out months in {wins} of {len(S)} repeats; "
              f"median held-out diff {S['diff'].median():+.1f} MW")
        summ = pd.DataFrame({"median weight": SW[list(GROUPS)].median(),
                             "share of runs at 0": (SW[list(GROUPS)] == 0).mean(),
                             "share of runs above 1": (SW[list(GROUPS)] > 1).mean()})
        print(summ.round(2).to_string())
        passed["stability (64 procedure)"] = wins >= 9

    # ---------------------------------------------------------- 4: weight the similar days by closeness
    if 4 in args.parts:
        print("\n4. Closer similar days count more (median weighted by 1/distance), equal weights, no tuning")
        rows = []
        key = tuple(sorted(eq_flat.items()))
        for nn in sorted({n, 50}):
            base = fc_val(key, W_flat(eq_flat), "median", nn)
            new = fc_val(key, W_flat(eq_flat), "idw", nn)
            for months, hn in [(months_A, "Apr-Dec 2024"), (months_B, "2025")]:
                d, lo, hi, v = heldout_diff(new, f_equal, months)
                rows.append({"variant": f"1/distance weighted, N={nn}", "scored_on": hn,
                             "MAE_plain_N25": mae_on(f_equal, months), "MAE_variant": mae_on(new, months),
                             "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
                print(f"  1/distance, N={nn:<3} on {hn:<13} plain {mae_on(f_equal, months):6.1f}  "
                      f"variant {mae_on(new, months):6.1f}  diff {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
            if nn != n:
                for months, hn in [(months_A, "Apr-Dec 2024"), (months_B, "2025")]:
                    d, lo, hi, v = heldout_diff(base, f_equal, months)
                    rows.append({"variant": f"plain median, N={nn}", "scored_on": hn,
                                 "MAE_plain_N25": mae_on(f_equal, months), "MAE_variant": mae_on(base, months),
                                 "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
                    print(f"  plain,      N={nn:<3} on {hn:<13} plain {mae_on(f_equal, months):6.1f}  "
                          f"variant {mae_on(base, months):6.1f}  diff {d:+5.1f}")
        M = pd.DataFrame(rows)
        M.to_csv(RESULTS / "65_members.csv", index=False)
        for v in M["variant"].unique():
            passed[v] = bool((M.loc[M["variant"] == v, "diff"] < 0).all())

    if 1 in args.parts or 2 in args.parts:
        print("\n1b. Post-hoc: only ADMIE's net load forecast at x4 (the weight that came back in 11 of 12 runs "
              "of part 2), fixed, scored on each half")
        x4 = {**eq_flat, "ADMIE net load forecast": 4.0}
        for members in ("median", "idw"):
            f = fc_val(tuple(sorted(x4.items())), W_flat(x4), members)
            for months, hn in [(months_A, "Apr-Dec 2024"), (months_B, "2025")]:
                d, lo, hi, v = heldout_diff(f, f_equal, months)
                print(f"  x4 {'+ 1/distance' if members == 'idw' else '            '} on {hn:<13} "
                      f"diff {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")

    if log:
        pd.DataFrame(log).to_csv(RESULTS / "65_search_log.csv", index=False)
    print("\nPassed the held-out check (rule set in advance):")
    for k, v in passed.items():
        print(f"  {k:<32} {'YES' if v else 'no'}")

    # ---------------------------------------------------------- 5: TEST and FRESH, for the record
    if 5 not in args.parts:
        return
    print("\n5. Tuned on all of VALIDATION, scored on TEST and FRESH (for the record, whatever passed)")
    c2 = pd.read_csv(RESULTS / "53_predictions.csv.gz", index_col=0, parse_dates=True)
    full = {"C2 (script 53)": c2[C2_COL],
            "Similar days, equal weights": forecast(D, W_flat(eq_flat), n, same, arch, VALIDATION[0], last)}
    p64 = descend(scorer(W_flat, vmonths), eq_flat, list(GROUPS))
    full["Similar days, tuned weights (64)"] = forecast(D, W_flat(p64), n, same, arch, VALIDATION[0], last)
    if 3 in args.parts:
        ph = descend(scorer(W_hours, vmonths), eq_hours, list(eq_hours))
        pd.DataFrame([{"weight": k, "value": v} for k, v in ph.items()]).to_csv(
            RESULTS / "65_hours_weights.csv", index=False)
        full["Similar days, weights by part of day"] = forecast(D, W_hours(ph), n, same, arch,
                                                                VALIDATION[0], last)
    if 4 in args.parts:
        full[f"Similar days, 1/distance, N={n}"] = forecast(D, W_flat(eq_flat), n, same, arch,
                                                            VALIDATION[0], last, members="idw")
    x4 = {**eq_flat, "ADMIE net load forecast": 4.0}
    full["Similar days, only net load x4 (post-hoc)"] = forecast(D, W_flat(x4), n, same, arch, VALIDATION[0], last)
    full["Similar days, net load x4 + 1/distance (post-hoc)"] = forecast(D, W_flat(x4), n, same, arch,
                                                                         VALIDATION[0], last, members="idw")
    P = pd.DataFrame(full).dropna()
    yy = y.reindex(P.index)
    P, yy = P[yy.notna()], yy[yy.notna()]
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh)] if fresh else [])
    T = pd.concat({pn: m60.table(P, yy, p)["MAE"] for pn, p in periods}, axis=1)
    T.to_csv(RESULTS / "65_final.csv")
    print(T.round(1).to_string())
    rows = []
    for a in [k for k in P if k.startswith("Similar days") and k != "Similar days, equal weights"]:
        for pn, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(P[a], p), in_period(P["Similar days, equal weights"], p),
                                         in_period(yy, p), rng)
            rows.append({"comparison": f"{a} vs equal weights", "period": pn, "diff": d, "ci_lo": lo,
                         "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "65_compare.csv", index=False)
    print("\nDifferences in MAE vs equal weights (negative = better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))
    print("\nSaved results\\65_*.csv")


if __name__ == "__main__":
    main()
