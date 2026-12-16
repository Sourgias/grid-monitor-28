import argparse
import copy
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from paths import PROJECT_DIR
from common import in_period, load_script

warnings.filterwarnings("ignore")

m36 = load_script("36_admie_error_model.py")
m59 = load_script("59_lstm_plus.py")

RESULTS = PROJECT_DIR / "results"
CHOOSE, CONFIRM = m59.CHOOSE, m59.CONFIRM
CHOOSE_TOL_MW = m59.CHOOSE_TOL_MW
FRESH_START = "2026-11-01"
C2 = "C2 (script 53)"
L3 = "L3 = L2 + refit"
TUNED = "L4 tuned"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_EPOCHS = 80
SEARCH_FOLDS = [(s, s + pd.offsets.MonthBegin(3)) for s in pd.date_range(CHOOSE[0], CHOOSE[1], freq="QS-JAN")]

DEFAULT = dict(hidden=48, layers=2, dropout=0.2, lr=1e-3, batch=32, wd=0.0, bidir=True,
               patience=8, val_days=60, refit=True, window=0)


def sample(rng):
    return dict(hidden=int(rng.choice([32, 48, 64, 96, 128])),
                layers=int(rng.choice([1, 2, 3])),
                dropout=round(float(rng.uniform(0.0, 0.4)), 2),
                lr=float(f"{10 ** rng.uniform(np.log10(3e-4), np.log10(3e-3)):.2g}"),
                batch=int(rng.choice([16, 32, 64])),
                wd=float(rng.choice([0.0, 1e-5, 1e-4, 1e-3])),
                bidir=bool(rng.choice([True, False])),
                patience=int(rng.choice([5, 8, 12])),
                val_days=int(rng.choice([30, 60, 90])),
                refit=bool(rng.choice([True, False])),
                window=int(rng.choice([0, 730])))


def train(Xtr, ytr, Xva, yva, p, seed, epochs=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = m59.DayLSTM(Xtr.shape[-1], p["hidden"], p["layers"], p["dropout"], p["bidir"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["wd"])
    Xt, yt = torch.from_numpy(Xtr).to(DEVICE), torch.from_numpy(ytr).to(DEVICE)
    if Xva is not None:
        Xv, yv = torch.from_numpy(Xva).to(DEVICE), torch.from_numpy(yva).to(DEVICE)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, best_ep = np.inf, None, 0, 0
    for ep in range(epochs or MAX_EPOCHS):
        model.train()
        for b in torch.randperm(len(Xt), generator=g).split(p["batch"]):
            b = b.to(DEVICE)
            opt.zero_grad()
            loss = (model(Xt[b]) - yt[b]).abs().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if Xva is not None:
            model.eval()
            with torch.no_grad():
                v = (model(Xv) - yv).abs().mean().item()
            if v < best - 1e-4:
                best, best_state, bad, best_ep = v, copy.deepcopy(model.state_dict()), 0, ep + 1
            else:
                bad += 1
                if bad >= p["patience"]:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_ep


def fit_predict(Xtr, ytr, Xte, p, seeds):
    Xtr, ytr_s, Xte, ym, ys = m59.scale_fold(Xtr, ytr, Xte)
    v = p["val_days"]
    Xfit, yfit, Xva, yva = Xtr[:-v], ytr_s[:-v], Xtr[-v:], ytr_s[-v:]
    Xt = torch.from_numpy(Xte).to(DEVICE)
    outs = []
    for s in range(seeds):
        model, ep = train(Xfit, yfit, Xva, yva, p, 42 + s)
        if p["refit"]:
            model, _ = train(Xtr, ytr_s, None, None, p, 42 + s, epochs=max(ep, 1))
        with torch.no_grad():
            outs.append(model(Xt).cpu().numpy())
    return np.mean(outs, axis=0) * ys + ym


def walk(D, adm, p, folds, seeds, label=""):
    rows = []
    for start, end in folds:
        cutoff = start - pd.Timedelta(days=1)
        tr = (D["days"] < cutoff) & D["ok_train"]
        if p["window"]:
            tr &= D["days"] >= cutoff - pd.Timedelta(days=p["window"])
        te = (D["days"] >= start) & (D["days"] < end) & D["ok_test"]
        if tr.sum() < m59.MIN_TRAIN_DAYS or not te.any():
            continue
        t0 = time.time()
        gap = fit_predict(D["X"][tr], D["gap"][tr], D["X"][te], p, seeds)
        for i, k in enumerate(np.flatnonzero(te)):
            idx = D["stamps"][k]
            rows.append(pd.Series(adm.reindex(idx).to_numpy() + gap[i], idx))
        if label:
            print(f"    {label} {start:%Y-%m}: {tr.sum()} training days, {te.sum()} days, {time.time() - t0:4.0f} s")
    return pd.concat(rows).sort_index()


def months(a, b):
    return [(m, m + pd.offsets.MonthBegin(1)) for m in pd.date_range(a, b, freq="MS")]


def show(p):
    return ", ".join(f"{k}={v}" for k, v in p.items())


def main():
    ap = argparse.ArgumentParser(description="random search of the LSTM settings on CHOOSE, then the pick on CONFIRM/FRESH.")
    ap.add_argument("--trials", type=int, default=30, help="settings tried in the search (the first is L3 of 59)")
    ap.add_argument("--top", type=int, default=3, help="best settings of the search rechecked month by month")
    ap.add_argument("--seeds", type=int, default=3, help="seeds averaged in the recheck and the final run")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random search")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    ap.add_argument("--resume", action="store_true", help="keep the trials already in results/67_search.csv")
    args = ap.parse_args()
    torch.set_num_threads(2)

    rng = np.random.default_rng(args.seed)
    configs = [dict(DEFAULT)] + [sample(rng) for _ in range(args.trials - 1)]
    y, adm, Xs = m59.build_inputs()
    D = m59.to_days(Xs["c2"], y, adm)
    print(f"{Xs['c2'].shape[1]} inputs, {len(D['days'])} days, device {DEVICE}")

    search_file = RESULTS / "67_search.csv"
    rows = []
    if args.resume and search_file.exists():
        rows = pd.read_csv(search_file).to_dict("records")
    done = {int(r["trial"]) for r in rows}
    print(f"\n1. search: {args.trials} settings, 1 seed, retrained every 3 months over CHOOSE")
    for i, p in enumerate(configs):
        if i in done:
            continue
        t0 = time.time()
        f = walk(D, adm, p, SEARCH_FOLDS, 1)
        s = m59.metrics(in_period(f, CHOOSE), in_period(y, CHOOSE))
        rows.append({"trial": i, **p, "MAE": s["MAE"], "Bias": s["Bias"], "minutes": (time.time() - t0) / 60})
        pd.DataFrame(rows).sort_values("MAE").to_csv(search_file, index=False)
        print(f"  trial {i:2d}: MAE {s['MAE']:6.1f}  bias {s['Bias']:6.1f}  {(time.time() - t0) / 60:4.1f} min  ({show(p)})")
    S = pd.DataFrame(rows).sort_values("MAE")
    pd.set_option("display.width", 220)
    print(S.head(10).round(4).to_string(index=False))

    c2 = pd.read_csv(m59.C2_FILE, index_col=0, parse_dates=True)
    p59 = RESULTS / "59_predictions.csv.gz"
    ref = {"ADMIE published": adm, C2: c2["C2 + curtailment + weather"]}
    if p59.exists():
        old = pd.read_csv(p59, index_col=0, parse_dates=True)
        if L3 in old:
            ref[L3] = old[L3]

    top = [int(t) for t in S["trial"].head(args.top)]
    print(f"\n2. recheck: trials {top}, {args.seeds} seeds, retrained every month over CHOOSE (as 59)")
    R = {}
    for t in top:
        R[f"T{t}"] = walk(D, adm, configs[t], months(CHOOSE[0], CHOOSE[1]), args.seeds, f"T{t}")
    Rdf = pd.DataFrame({**ref, **R})
    Rdf = in_period(Rdf, CHOOSE).dropna()
    rc = m59.table(Rdf, y.reindex(Rdf.index), CHOOSE)
    rc.to_csv(RESULTS / "67_recheck.csv")
    print(rc.round(2).to_string())
    best = min(R, key=lambda k: rc.loc[k, "MAE"])
    p = configs[int(best[1:])]
    print(f"  -> tuned settings: {best} ({show(p)})")

    end = args.fresh_end or CONFIRM[1]
    print(f"\n3. the tuned settings from {CONFIRM[0]} to {end}")
    later = walk(D, adm, p, months(CONFIRM[0], end), args.seeds, best)
    preds = {**ref, TUNED: pd.concat([R[best], later]).sort_index()}
    Pdf = pd.DataFrame(preds)
    Pdf = Pdf[Pdf.index >= pd.Timestamp(CHOOSE[0])].dropna()
    Pdf = Pdf[Pdf.index <= pd.Timestamp(end) + pd.Timedelta(hours=23)]
    yy = y.reindex(Pdf.index)
    Pdf, yy = Pdf[yy.notna()], yy[yy.notna()]
    Pdf["Blend 50/50: L4 + C2"] = (Pdf[TUNED] + Pdf[C2]) / 2
    Pdf["Blend, monthly weight: L4 + C2"] = m59.blend_monthly(Pdf[TUNED], Pdf[C2], yy)
    Pdf = Pdf.dropna()
    yy = yy.reindex(Pdf.index)
    Pdf.assign(actual=yy).to_csv(RESULTS / "67_predictions.csv.gz", compression="gzip")

    periods = [("CHOOSE", CHOOSE), ("CONFIRM", CONFIRM)]
    if args.fresh_end:
        periods.append(("FRESH", (FRESH_START, args.fresh_end)))
    for name, per in periods:
        tb = m59.table(Pdf, yy, per)
        tb.to_csv(RESULTS / f"67_{name.lower()}.csv")
        print(f"\n{name} {per[0]} -> {per[1]} ({int(tb['hours'].iloc[0])} hours, the same for all):")
        print(tb.round(2).to_string())
        if name == "CHOOSE":
            cands = [c for c in Pdf if c == TUNED or c.startswith("Blend")]
            pick = min(cands, key=lambda k: tb.loc[k, "MAE"])
            if tb.loc[C2, "MAE"] - tb.loc[pick, "MAE"] <= CHOOSE_TOL_MW:
                print(f"  best new forecast: {pick}, but it does not beat C2 by more than {CHOOSE_TOL_MW} MW -> keep C2")
                pick = C2
            print(f"  -> PICKED: {pick}")

    rng = np.random.default_rng(42)
    pairs = [(TUNED, C2)] + [(c, C2) for c in Pdf if c.startswith("Blend")]
    if L3 in Pdf:
        pairs.append((TUNED, L3))
    out = []
    for a, b in pairs:
        for name, per in periods:
            d, lo, hi, v = m36.boot_diff(in_period(Pdf[a], per), in_period(Pdf[b], per), in_period(yy, per), rng)
            out.append({"comparison": f"{a} vs {b}", "period": name, "diff": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(out)
    C.to_csv(RESULTS / "67_compare.csv", index=False)
    print("\ndifferences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))
    print("\nsaved results/67_*.csv and results/67_predictions.csv.gz")


if __name__ == "__main__":
    main()
