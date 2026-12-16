r"""
74_lstm_blend_tuned.py  -  a tuned two-way LSTM, blended 50/50 with the tuned C2 of script 70
------------------------------------------------------------------------------------------------------
Needs   : what 59 needs (PyTorch; a CUDA build uses the GPU), results\70_predictions.csv.gz (run 70 first)
Writes  : results\74_configs.csv, results\74_search.csv, results\74_split.csv, results\74_stability.csv,
          results\74_final.csv, results\74_compare.csv, results\74_predictions.csv.gz

WHY
  The LSTM of 59 (L2: two-way, inputs of C2) was never tuned: its settings were set by hand. Alone it
  lost to C2, but blended 50/50 with C2 it was clearly better on 2026 (-10 MW), because its errors differ
  from C2's (Wang et al. 2023: combinations need diverse members). C2 itself is now tuned (70), so the
  blend must be built with the tuned C2. A teammate is tuning the same LSTM; this is an independent check
  with other code, other seeds and the tuned C2.

WHAT IS SEARCHED (inputs = C2's, two-way LSTM, absolute error)
  N_CONFIGS random settings (seed 71, kept from the first run as 71_lstm_blend_tuned.py) of hidden size, layers, dropout, learning rate, batch size and
  NUMBER OF EPOCHS, plus 59's L2 setting (with its maximum of 80 epochs). No early stopping: in a first
  quick run, early stopping on the last 60 training days (one season only) stopped almost every fit
  around epoch 2, so the LSTM underfitted. The number of epochs is chosen like every other setting, on
  VALIDATION, with the checks below. That change was made BEFORE the real run, from the quick run's
  epoch counts only, not from its scores. The forecast that is scored is always the BLEND: (LSTM + tuned C2) / 2.
  The weight is fixed at 50/50 BEFORE running (no weight is estimated: the combination puzzle, 69).

PARTS (parts 1-3 use VALIDATION only; TEST and FRESH are only scored in part 4)
  1 search     one seed, the LSTM refit every 3 months (Apr, Jul, Oct 2024; Jan, Apr, Jul, Oct 2025)
               to keep the search affordable; each refit forecasts the next 3 months
  2 split      pick the best setting on Apr-Dec 2024 and score it on 2025 against the tuned C2,
               and the reverse
  3 stability  12 random halves of the 21 VALIDATION months: pick on one half, score on the other
  4 final      the best setting on all of VALIDATION, refit EVERY MONTH with SEEDS seeds over
               VALIDATION, TEST and FRESH; the blend next to the tuned C2

RULES, SET BEFORE RUNNING (not changed after seeing results)
  - The tuning "generalises" only if the picked blend beats the tuned C2 on BOTH held-out halves of
    part 2 AND in at least 9 of 12 repeats of part 3.
  - The blend replaces the tuned C2 only if the tuning generalises AND, in part 4, the blend beats the
    tuned C2 on VALIDATION by more than 2 MW AND the day-block bootstrap of 36 says "clearly BETTER".
  - TEST (already seen) and FRESH are reported for the record; nothing is chosen on them. A large gain
    on TEST alone is reported as such, not acted on.
  - All forecasts are scored on the same hours (days the LSTM cannot forecast, e.g. clock changes,
    are left out for everyone).

Run:  python 74_lstm_blend_tuned.py --fresh-end 2026-12-08        (GPU: about 1 hour; close games first)
      python 74_lstm_blend_tuned.py --configs 2 --seeds 1        (quick check that everything runs)
      python 74_lstm_blend_tuned.py --dry-run --configs 2        (no PyTorch: checks the pipeline)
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
C2_FILE = RESULTS / "70_predictions.csv.gz"
C2_COL = "C2 tuned"
VALIDATION = ("2024-04-01", "2025-12-31")
HALF_A = ("2024-04-01", "2024-12-31")
HALF_B = ("2025-01-01", "2025-12-31")
TEST = ("2026-01-01", "2026-10-31")
TOL_MW = 2.0
N_CONFIGS = 40
SEEDS = 3
REPEATS = 12
L2_SETTING = dict(hidden=48, layers=2, dropout=0.2, lr=1e-3, batch=32, epochs=80)   # 59's L2
SPACE = dict(hidden=[32, 64, 96, 128, 192], layers=[1, 2, 3], dropout=[0.1, 0.2, 0.33, 0.5],
             lr=[5e-4, 1e-3, 2e-3], batch=[16, 32, 64], epochs=[10, 20, 40, 80])

m59 = load_script("59_lstm_plus.py")
m36 = m59.m36

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except Exception:
    HAVE_TORCH = False
    DEVICE = None


# ------------------------------------------------------------------ training (59's model, on the GPU if there is one)
def train_one(Xtr, ytr, cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = m59.DayLSTM(Xtr.shape[-1], cfg["hidden"], cfg["layers"], cfg["dropout"], True).to(DEVICE)
    loss_fn = nn.L1Loss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    Xt, yt = torch.from_numpy(Xtr).to(DEVICE), torch.from_numpy(ytr).to(DEVICE)
    g = torch.Generator().manual_seed(seed)
    for _ in range(cfg["epochs"]):
        model.train()
        for b in torch.randperm(len(Xt), generator=g).split(cfg["batch"]):
            b = b.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


def fit_predict(Xtr, ytr, Xte, cfg, seeds, dry):
    """Predicted gap in MW, shape (test days, 24); a fixed number of epochs on all training days."""
    if dry:
        return np.repeat(np.nanmean(ytr, axis=0, keepdims=True), len(Xte), axis=0), 0
    Xtr, ytr_s, Xte, ym, ys = m59.scale_fold(Xtr, ytr, Xte)
    outs = []
    for s in range(seeds):
        model = train_one(Xtr, ytr_s, cfg, seed=71 + s)
        with torch.no_grad():
            outs.append(model(torch.from_numpy(Xte).to(DEVICE)).cpu().numpy())
    return np.mean(outs, axis=0) * ys + ym, cfg["epochs"]


def walk_forward(D, adm, cfg, starts, step_months, seeds, dry, label):
    """Refit at each start month; each refit forecasts the next step_months months."""
    rows = []
    for m in starts:
        cutoff = m - pd.Timedelta(days=1)                 # days < m-1 are measured by 12:00 on m-1
        tr = (D["days"] < cutoff) & D["ok_train"]
        te = (D["days"] >= m) & (D["days"] < m + pd.DateOffset(months=step_months)) & D["ok_test"]
        if not te.any():
            continue
        t0 = time.time()
        gap_hat, ep = fit_predict(D["X"][tr], D["gap"][tr], D["X"][te], cfg, seeds, dry)
        for i, k in enumerate(np.flatnonzero(te)):
            idx = D["stamps"][k]
            rows.append(pd.Series(adm.reindex(idx).to_numpy() + gap_hat[i], idx))
        print(f"      {label} {m:%Y-%m}: {tr.sum()} training days, {te.sum()} days, {ep} epochs, "
              f"{time.time() - t0:4.0f} s")
    return pd.concat(rows).sort_index()


# ------------------------------------------------------------------ settings and scoring
def configs(n):
    rng = np.random.default_rng(71)
    out, seen = [("as 59 L2", L2_SETTING)], {tuple(L2_SETTING.values())}
    while len(out) < n + 1:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        c = {k: (float(v) if k in ("dropout", "lr") else int(v)) for k, v in c.items()}
        if tuple(c.values()) in seen:
            continue
        seen.add(tuple(c.values()))
        out.append((f"S{len(out):02d}", c))
    return out


def mae(f, y, period):
    e = (in_period(f, period) - in_period(y, period)).dropna()
    return e.abs().mean()


def mae_months(f, y, months):
    k = f.index.to_period("M").isin(months)
    return (f[k] - y.reindex(f.index)[k]).abs().mean()


def main():
    ap = argparse.ArgumentParser(description="Tuned LSTM blended 50/50 with the tuned C2 (70).")
    ap.add_argument("--fresh-end", default=None, help="last day of the fresh test, e.g. 2026-12-08")
    ap.add_argument("--configs", type=int, default=N_CONFIGS, help="number of random settings")
    ap.add_argument("--seeds", type=int, default=SEEDS, help="seeds in the final part")
    ap.add_argument("--dry-run", action="store_true", help="stand-in model instead of the LSTM")
    args = ap.parse_args()
    dry = args.dry_run or not HAVE_TORCH
    fresh = ("2026-11-01", args.fresh_end) if args.fresh_end else None
    rng = np.random.default_rng(42)
    pd.set_option("display.width", 220)
    print(("DRY RUN (stand-in model)" if dry else f"PyTorch {torch.__version__} on {DEVICE}"
           + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else " (no GPU found: slow)")))

    y, adm, Xs = m59.build_inputs()
    D = m59.to_days(Xs["c2"], y, adm)
    c2 = m36.read(C2_FILE)[C2_COL]
    print(f"inputs: {Xs['c2'].shape[1]} columns, {len(D['days'])} days; tuned C2 from {C2_FILE.name}")
    CF = configs(args.configs)
    pd.DataFrame([{"name": n, **c} for n, c in CF]).to_csv(RESULTS / "74_configs.csv", index=False)

    # ---------------- 1. search: quarterly refits over VALIDATION, one seed, scored as the 50/50 blend
    quarters = pd.date_range(VALIDATION[0], "2025-10-01", freq="3MS")
    t0 = time.time()
    B = {}
    for i, (name, cfg) in enumerate(CF):
        print(f"  {i + 1:>2}/{len(CF)} {name} {cfg}")
        lstm = walk_forward(D, adm, cfg, quarters, 3, 1, dry, name)
        lstm = lstm[(lstm.index >= pd.Timestamp(VALIDATION[0])) & (lstm.index <= pd.Timestamp(VALIDATION[1]) + pd.Timedelta(hours=23))]
        B[name] = ((lstm + c2.reindex(lstm.index)) / 2).dropna()
        print(f"      -> blend {mae(B[name], y, VALIDATION):6.1f} MW, LSTM alone {mae(lstm, y, VALIDATION):6.1f} MW")
    print(f"1. search done in {(time.time() - t0) / 60:.0f} min")
    common = sorted(set.intersection(*[set(b.index) for b in B.values()]))
    B = {k: b.reindex(common) for k, b in B.items()}
    C2v = c2.reindex(common)
    S = pd.DataFrame([{"setting": k, "MAE_validation": mae(b, y, VALIDATION), "MAE_2024": mae(b, y, HALF_A),
                       "MAE_2025": mae(b, y, HALF_B)} for k, b in B.items()]).sort_values("MAE_validation")
    S.to_csv(RESULTS / "74_search.csv", index=False)
    print(f"\n   blends on VALIDATION (tuned C2 alone on the same hours: {mae(C2v, y, VALIDATION):.1f} MW):")
    print(S.round(1).to_string(index=False))

    # ---------------- 2. split
    rows = []
    for pick_on, score_on in [(HALF_A, HALF_B), (HALF_B, HALF_A)]:
        best = min(B, key=lambda k: mae(B[k], y, pick_on))
        d, lo, hi, v = m36.boot_diff(in_period(B[best], score_on), in_period(C2v, score_on), in_period(y, score_on), rng)
        rows.append({"picked on": f"{pick_on[0][:7]}..{pick_on[1][:7]}", "scored on": f"{score_on[0][:7]}..{score_on[1][:7]}",
                     "setting": best, "diff vs tuned C2": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    SP = pd.DataFrame(rows)
    SP.to_csv(RESULTS / "74_split.csv", index=False)
    print("\n2. Split (negative = the blend is better than the tuned C2 on months it did not see):")
    print(SP.round(1).to_string(index=False))
    split_ok = bool((SP["diff vs tuned C2"] < 0).all())

    # ---------------- 3. stability
    months = pd.period_range(VALIDATION[0], VALIDATION[1], freq="M")
    rows = []
    for r in range(REPEATS):
        pick = np.sort(rng.choice(len(months), size=len(months) // 2, replace=False))
        mp, ms = months[pick], months.delete(pick)
        best = min(B, key=lambda k: mae_months(B[k], y, mp))
        rows.append({"repeat": r + 1, "setting": best,
                     "diff vs tuned C2 on held-out half": mae_months(B[best], y, ms) - mae_months(C2v, y, ms)})
    ST = pd.DataFrame(rows)
    ST.to_csv(RESULTS / "74_stability.csv", index=False)
    wins = int((ST["diff vs tuned C2 on held-out half"] < 0).sum())
    print(f"\n3. Stability: the blend beats the tuned C2 on the held-out half in {wins} of {REPEATS} repeats")
    print(ST.round(1).to_string(index=False))
    generalises = split_ok and wins >= 9
    print(f"   -> tuning generalises: {'YES' if generalises else 'NO'}")

    # ---------------- 4. final: monthly refits, several seeds, VALIDATION + TEST (+ FRESH)
    best = min(B, key=lambda k: mae(B[k], y, VALIDATION))
    cfg = dict(CF)[best]
    last = fresh[1] if fresh else TEST[1]
    monthly = pd.date_range(VALIDATION[0], pd.Timestamp(last).to_period("M").to_timestamp(), freq="MS")
    print(f"\n4. Final: {best} {cfg}, refit every month with {args.seeds} seed(s), {len(monthly)} months")
    lstm = walk_forward(D, adm, cfg, monthly, 1, args.seeds, dry, best)
    P = pd.DataFrame({"C2 tuned (70)": c2, f"LSTM {best}": lstm}).dropna()
    P["Blend 50/50: LSTM + tuned C2"] = (P[f"LSTM {best}"] + P["C2 tuned (70)"]) / 2
    yy = y.reindex(P.index)
    P, yy = P[yy.notna()], yy[yy.notna()]
    P.assign(actual=yy).to_csv(RESULTS / "74_predictions.csv.gz", compression="gzip")
    periods = [("VALIDATION", VALIDATION), ("TEST", TEST)] + ([("FRESH", fresh)] if fresh else [])
    FT = pd.DataFrame({name: {k: mae(P[k], yy, p) for k in P} for name, p in periods})
    FT.to_csv(RESULTS / "74_final.csv")
    print("   MAE (MW), same hours for all:")
    print(FT.round(1).to_string())
    rows = []
    for name, p in periods:
        d, lo, hi, v = m36.boot_diff(in_period(P["Blend 50/50: LSTM + tuned C2"], p), in_period(P["C2 tuned (70)"], p),
                                     in_period(yy, p), rng)
        rows.append({"period": name, "diff (blend - tuned C2)": d, "ci_lo": lo, "ci_hi": hi, "verdict": v})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "74_compare.csv", index=False)
    print("\n   Differences, 95% day-block bootstrap (negative = the blend is better):")
    print(C.round(1).to_string(index=False))

    v = C.set_index("period").loc["VALIDATION"]
    ok = generalises and v["diff (blend - tuned C2)"] < -TOL_MW and v["verdict"] == "clearly BETTER"
    print("\n5. " + ("The blend REPLACES the tuned C2." if ok else
                     "The tuned C2 STAYS (needs: tuning generalises, > 2 MW and clearly better on VALIDATION)."))
    print("\nSaved results\\74_*.csv and results\\74_predictions.csv.gz")


if __name__ == "__main__":
    main()
