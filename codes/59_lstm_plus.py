r"""
59_lstm_plus.py  -  can a better LSTM beat our final model (C2 of script 53)?
------------------------------------------------------------------------------------------------------
Needs   : what 53 needs, plus results\53_predictions.csv.gz (run 53 first), and PyTorch
          (pip install torch). Without PyTorch, --dry-run checks the whole pipeline with a stand-in model.
Writes  : results\59_predictions.csv.gz, results\59_choose.csv, results\59_confirm.csv,
          results\59_compare.csv, results\59_fresh.csv (only with --fresh-end)

IDEA
  Same target as 36 and 53: the model learns ADMIE's gap to the grid meters (actual - ADMIE) and the
  forecast is ADMIE + predicted gap. One sample = one whole day: 24 hours x inputs, so the LSTM sees the
  day as a sequence. Every input of day D is known at 12:00 on D-1, so the LSTM may read the day in
  both directions (at 08:00 it can already "see" what ADMIE expects at midday).

THE CANDIDATES
  L0 as shared      : one-way LSTM, squared error, inputs of 36, 50 epochs, one seed (the teammate's setup)
  L1 two-way, MAE   : two-way LSTM, absolute error (what we are judged on), early stopping on the last
                      60 training days, average of several seeds; inputs of 36
  L2 = L1 + C2 in.  : L1 with the inputs of C2: + curtailment hints + real weather forecasts (from 53)
  Blends with C2    : the best L with C2 from script 53, 50/50, and with one weight per month chosen
                      on the months before it only

THE RULE (as 53)
  Walk-forward by month: each month is forecast by models trained only on days already measured at
  12:00 on the day before the month starts (up to the day before yesterday).
  CHOOSE  = April 2024 - December 2025: settings and the pick are decided here only.
  CONFIRM = January - October 2026: already looked at for 53, so it is no longer a blind test.
  FRESH   = from November 2026 (--fresh-end): the honest test, once the files exist (30, 31, 33, 53).
  Scores are on the same hours for every forecast; differences get the day-block bootstrap of 36.

Run:  python 59_lstm_plus.py                 (all candidates; roughly 1-2 hours on a laptop CPU)
      python 59_lstm_plus.py --seeds 1         (quicker first look: one seed for L1/L2)
      python 59_lstm_plus.py --cands L1,L2   (skip the reference L0)
      python 59_lstm_plus.py --dry-run       (no PyTorch: checks data, walk-forward and scoring)
"""

import argparse
import copy
import os
import time
import warnings

import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import in_period, load_script

warnings.filterwarnings("ignore")

WF_START, WF_END = "2024-04-01", "2026-10-01"      # first and last month forecast
CHOOSE = ("2024-04-01", "2025-12-31")
CONFIRM = ("2026-01-01", "2026-10-31")
CHOOSE_TOL_MW = 2.0
RESULTS = PROJECT_DIR / "results"
C2_FILE = RESULTS / "53_predictions.csv.gz"
C2_COL = "C2 + curtailment + weather"

MIN_TRAIN_DAYS = 365
VAL_DAYS = 60                   # early stopping: the last 60 training days are held out
PATIENCE = 8
WEIGHT_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)

CANDIDATES = {
    "L0 as shared (one-way, MSE)": dict(inputs="36", bidir=False, loss="mse", seeds=1, early=False,
                                        epochs=50, hidden=32, layers=2, dropout=0.2, lr=1e-3, batch=32),
    "L1 two-way, MAE, early stop": dict(inputs="36", bidir=True, loss="mae", seeds=3, early=True,
                                        epochs=80, hidden=48, layers=2, dropout=0.2, lr=1e-3, batch=32),
    "L2 = L1 + C2 inputs": dict(inputs="c2", bidir=True, loss="mae", seeds=3, early=True,
                                epochs=80, hidden=48, layers=2, dropout=0.2, lr=1e-3, batch=32),
    "L3 = L2 + refit": dict(inputs="c2", bidir=True, loss="mae", seeds=3, early=True, refit=True,
                            epochs=80, hidden=48, layers=2, dropout=0.2, lr=1e-3, batch=32),
}
SHORT = {k.split()[0]: k for k in CANDIDATES}

m36 = load_script("36_admie_error_model.py")
m50 = load_script("50_own_forecast.py")
m53 = load_script("53_tune_2024_26.py")

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


# ------------------------------------------------------------------ inputs: the same as 53
def build_inputs():
    y, adm, F, A, W, P = m36.build_features()
    h = m36.read(m36.HOURLY_FILE)
    K = m53.curtailment_features(y.index, F, A, h)
    V1, V2 = m50.build(y, F, P)
    WX = V2[[c for c in V2 if c not in V1 and c not in K and c not in F and c not in A]]

    def join(parts):
        X = pd.concat(parts, axis=1)
        return X.loc[:, ~X.columns.duplicated()].astype("float32")

    return y, adm, {"36": join([F, A]), "c2": join([F, A, K, WX])}


def to_days(X, y, adm):
    """One sample per day with exactly 24 consecutive hours (clock-change days are left to C2)."""
    gap = (y - adm).reindex(X.index)
    admr = adm.reindex(X.index)
    days, xs, gs, ok_train, ok_test, stamps = [], [], [], [], [], []
    for day, pos in X.groupby(X.index.normalize()).indices.items():
        if len(pos) != 24:
            continue
        idx = X.index[pos]
        if not (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all():
            continue
        g = gap.iloc[pos].to_numpy("float32")
        a = admr.iloc[pos].to_numpy("float32")
        days.append(day)
        xs.append(X.iloc[pos].to_numpy("float32"))
        gs.append(g)
        ok_train.append(np.isfinite(g).all())      # a training day needs the actual of every hour
        ok_test.append(np.isfinite(a).all())       # a forecast day needs ADMIE's forecast of every hour
        stamps.append(idx)
    return {"days": pd.DatetimeIndex(days), "X": np.stack(xs), "gap": np.stack(gs),
            "ok_train": np.array(ok_train), "ok_test": np.array(ok_test), "stamps": stamps}


# ------------------------------------------------------------------ the model
if HAVE_TORCH:
    class DayLSTM(nn.Module):
        def __init__(self, n_in, hidden, layers, dropout, bidir):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0, bidirectional=bidir)
            self.out = nn.Linear(hidden * (2 if bidir else 1), 1)

        def forward(self, x):
            z, _ = self.lstm(x)
            return self.out(z).squeeze(-1)          # one gap per hour


def scale_fold(Xtr, ytr, Xte):
    """Medians and scaling from the training days only."""
    n_f = Xtr.shape[-1]
    flat = Xtr.reshape(-1, n_f)
    med = np.nanmedian(flat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fill = lambda a: np.where(np.isnan(a), med, a)
    Xtr, Xte = fill(Xtr), fill(Xte)
    mu, sd = Xtr.reshape(-1, n_f).mean(0), Xtr.reshape(-1, n_f).std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym, ys = float(ytr.mean()), float(ytr.std()) or 1.0
    return Xtr.astype("float32"), ((ytr - ym) / ys).astype("float32"), Xte.astype("float32"), ym, ys


def train_one(Xtr, ytr, Xva, yva, cfg, seed, epochs=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DayLSTM(Xtr.shape[-1], cfg["hidden"], cfg["layers"], cfg["dropout"], cfg["bidir"])
    loss_fn = nn.L1Loss() if cfg["loss"] == "mae" else nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best, best_state, bad, best_ep = np.inf, None, 0, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs or cfg["epochs"]):
        model.train()
        for b in torch.randperm(len(Xt), generator=g).split(cfg["batch"]):
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if Xva is not None:
            model.eval()
            with torch.no_grad():
                v = (model(torch.from_numpy(Xva)) - torch.from_numpy(yva)).abs().mean().item()
            if v < best - 1e-4:
                best, best_state, bad, best_ep = v, copy.deepcopy(model.state_dict()), 0, ep + 1
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_ep


def fit_predict(Xtr, ytr, Xte, cfg, dry_run):
    """Predicted gap in MW, shape (test days, 24)."""
    if dry_run:                                       # stand-in: the average gap of each hour in training
        return np.repeat(np.nanmean(ytr, axis=0, keepdims=True), len(Xte), axis=0)
    Xtr, ytr_s, Xte, ym, ys = scale_fold(Xtr, ytr, Xte)
    if cfg["early"] and len(Xtr) > VAL_DAYS + MIN_TRAIN_DAYS // 2:
        Xfit, yfit, Xva, yva = Xtr[:-VAL_DAYS], ytr_s[:-VAL_DAYS], Xtr[-VAL_DAYS:], ytr_s[-VAL_DAYS:]
    else:
        Xfit, yfit, Xva, yva = Xtr, ytr_s, None, None
    outs = []
    for s in range(cfg["seeds"]):
        model, best_ep = train_one(Xfit, yfit, Xva, yva, cfg, seed=42 + s)
        if cfg.get("refit") and Xva is not None:
            model, _ = train_one(Xtr, ytr_s, None, None, cfg, seed=42 + s, epochs=max(best_ep, 1))
        with torch.no_grad():
            outs.append(model(torch.from_numpy(Xte)).numpy())
    return np.mean(outs, axis=0) * ys + ym


def walk_forward(D, adm, cfg, months, dry_run, label):
    rows = []
    for m in months:
        cutoff = m - pd.Timedelta(days=1)            # days < m-1: measured by 12:00 on m-1
        tr = (D["days"] < cutoff) & D["ok_train"]
        te = (D["days"] >= m) & (D["days"] < m + pd.offsets.MonthBegin(1)) & D["ok_test"]
        if tr.sum() < MIN_TRAIN_DAYS or not te.any():
            print(f"    {m:%Y-%m}: skipped ({tr.sum()} training days, {te.sum()} days to forecast)")
            continue
        t0 = time.time()
        gap_hat = fit_predict(D["X"][tr], D["gap"][tr], D["X"][te], cfg, dry_run)
        for i, k in enumerate(np.flatnonzero(te)):
            idx = D["stamps"][k]
            rows.append(pd.Series(adm.reindex(idx).to_numpy() + gap_hat[i], idx))
        print(f"    {label} {m:%Y-%m}: {tr.sum()} training days, {te.sum()} days, {time.time() - t0:4.0f} s")
    return pd.concat(rows).sort_index()


# ------------------------------------------------------------------ scoring
def metrics(f, y):
    d = pd.DataFrame({"f": f, "y": y}).dropna()
    e = d["f"] - d["y"]
    return {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "Bias": e.mean(),
            "R2": 1 - (e ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum(), "hours": len(d)}


def table(P, y, period):
    return pd.DataFrame({k: metrics(in_period(P[k], period), in_period(y, period)) for k in P}).T


def blend_monthly(a, b, y):
    """w*a + (1-w)*b, with w for each month chosen on the months before it only (0.5 until 3 months exist)."""
    d = pd.DataFrame({"a": a, "b": b, "y": y}).dropna(subset=["a", "b"])
    month = d.index.to_period("M")
    out = pd.Series(index=d.index, dtype=float)
    for m in month.unique():
        past = d[(month < m) & d["y"].notna()]
        w = 0.5
        if past.index.to_period("M").nunique() >= 3:
            w = min(WEIGHT_GRID, key=lambda v: (v * past["a"] + (1 - v) * past["b"] - past["y"]).abs().mean())
        cur = month == m
        out[cur] = w * d.loc[cur, "a"] + (1 - w) * d.loc[cur, "b"]
    return out


def main():
    ap = argparse.ArgumentParser(description="LSTM candidates against C2 of script 53.")
    ap.add_argument("--cands", default="L0,L1,L2,L3", help="which candidates, e.g. L1,L2")
    ap.add_argument("--seeds", type=int, default=None, help="override the number of seeds of L1/L2")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-09 "
                                                      "(needs the November files in 31/33 and 53 re-run)")
    ap.add_argument("--dry-run", action="store_true", help="stand-in model instead of the LSTM (no PyTorch)")
    args = ap.parse_args()
    dry = args.dry_run or not HAVE_TORCH
    if dry and not args.dry_run:
        print("PyTorch is not installed (pip install torch): running as --dry-run.")
    if HAVE_TORCH and not dry:
        torch.set_num_threads(max(1, os.cpu_count() or 1))

    names = [SHORT[c.strip()] for c in args.cands.split(",") if c.strip()]
    if args.seeds:
        for n in names:
            if CANDIDATES[n]["early"]:
                CANDIDATES[n]["seeds"] = args.seeds
    end = WF_END
    fresh = None
    if args.fresh_end:
        fresh = ("2026-11-01", args.fresh_end)
        end = pd.Timestamp(args.fresh_end).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    months = pd.date_range(WF_START, end, freq="MS")

    RESULTS.mkdir(exist_ok=True)
    y, adm, Xs = build_inputs()
    print(f"inputs: 36 -> {Xs['36'].shape[1]} columns, C2 -> {Xs['c2'].shape[1]} columns; "
          f"{'DRY RUN (stand-in model)' if dry else 'PyTorch ' + torch.__version__}")

    preds = {"ADMIE published": adm[adm.index >= pd.Timestamp(WF_START)]}
    have_c2 = C2_FILE.exists()
    if have_c2:
        c2 = pd.read_csv(C2_FILE, index_col=0, parse_dates=True)
        preds["ADMIE minus its usual offset"] = c2["ADMIE minus its usual offset"]
        preds["C2 (script 53)"] = c2[C2_COL]
    else:
        print(f"{C2_FILE.name} not found: run 53 first to compare with C2 (continuing without it)")

    days = {k: to_days(X, y, adm) for k, X in Xs.items()}
    for n in names:
        cfg = CANDIDATES[n]
        print(f"\n{n}  ({cfg['seeds']} seed{'s' if cfg['seeds'] > 1 else ''})")
        preds[n] = walk_forward(days[cfg["inputs"]], adm, cfg, months, dry, n.split()[0])

    # same hours for everyone: only hours where every forecast exists
    Pdf = pd.DataFrame(preds)
    Pdf = Pdf[Pdf.index >= pd.Timestamp(WF_START)].dropna()
    yy = y.reindex(Pdf.index)
    Pdf = Pdf[yy.notna()]
    yy = yy[yy.notna()]

    # 1. CHOOSE: pick the best LSTM, then blend it with C2
    ch = table(Pdf, yy, CHOOSE)
    lstm = [n for n in names]
    best = min(lstm, key=lambda k: ch.loc[k, "MAE"])
    if have_c2:
        Pdf[f"Blend 50/50: {best.split()[0]} + C2"] = (Pdf[best] + Pdf["C2 (script 53)"]) / 2
        Pdf[f"Blend, monthly weight: {best.split()[0]} + C2"] = blend_monthly(Pdf[best], Pdf["C2 (script 53)"], yy)
        Pdf = Pdf.dropna()
        yy = yy.reindex(Pdf.index)
        ch = table(Pdf, yy, CHOOSE)
    Pdf.assign(actual=yy).to_csv(RESULTS / "59_predictions.csv.gz", compression="gzip")
    ch.to_csv(RESULTS / "59_choose.csv")
    pd.set_option("display.width", 220)
    print(f"\n1. CHOOSE {CHOOSE[0]} -> {CHOOSE[1]} ({int(ch['hours'].iloc[0])} hours, the same for all):")
    print(ch.round(2).to_string())
    contenders = lstm + [c for c in Pdf if c.startswith("Blend")]
    pick = min(contenders, key=lambda k: ch.loc[k, "MAE"])
    if have_c2 and ch.loc["C2 (script 53)", "MAE"] - ch.loc[pick, "MAE"] <= CHOOSE_TOL_MW:
        print(f"  best new forecast: {pick}, but it does not beat C2 by more than {CHOOSE_TOL_MW} MW -> keep C2")
        pick = "C2 (script 53)"
    print(f"  -> PICKED: {pick}")

    # 2. CONFIRM and FRESH
    co = table(Pdf, yy, CONFIRM)
    co.to_csv(RESULTS / "59_confirm.csv")
    print(f"\n2. CONFIRM {CONFIRM[0]} -> {CONFIRM[1]} (already seen for 53: not blind):")
    print(co.round(2).to_string())
    periods = [("CHOOSE", CHOOSE), ("CONFIRM", CONFIRM)]
    if fresh:
        fr = table(Pdf, yy, fresh)
        fr.to_csv(RESULTS / "59_fresh.csv")
        print(f"\n3. FRESH {fresh[0]} -> {fresh[1]} (the honest test):")
        print(fr.round(2).to_string())
        periods.append(("FRESH", fresh))

    # 3. are the differences real? day-block bootstrap, as in 36
    rng = np.random.default_rng(42)
    pairs = []
    if have_c2:
        pairs += [(best, "C2 (script 53)")] + [(c, "C2 (script 53)") for c in Pdf if c.startswith("Blend")]
    if "L0 as shared (one-way, MSE)" in Pdf and best != "L0 as shared (one-way, MSE)":
        pairs.append((best, "L0 as shared (one-way, MSE)"))
    rows = []
    for a, b in pairs:
        for pname, p in periods:
            d, lo, hi, v = m36.boot_diff(in_period(Pdf[a], p), in_period(Pdf[b], p), in_period(yy, p), rng)
            rows.append({"comparison": f"{a} vs {b}", "period": pname, "diff": d, "ci_lo": lo, "ci_hi": hi,
                         "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "59_compare.csv", index=False)
    print("\nDifferences in MAE (first minus second; negative = first is better), 95% day-block bootstrap:")
    print(C.round(1).to_string(index=False))
    print("\nSaved results\\59_*.csv and results\\59_predictions.csv.gz")


if __name__ == "__main__":
    main()
