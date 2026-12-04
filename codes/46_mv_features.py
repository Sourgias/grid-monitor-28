r"""
46_mv_features.py  -  do distribution-network RES measurements improve our correction model?
-----------------
Needs:    36_admie_error_model.py and 45_resmv_compare.py (same folder, reused)
          data\admie\raw\RESMV\*.xlsx (44), and everything 36 needs
Produces: results\46_mv_features.csv   MAE of the model with and without MV features,
                                       choose (2022) / confirm (2023), bootstrap verdict

Question: ADMIE's net-load forecast sits ~120 MW below the grid meters; distribution-network
generation explains the demand gap but cancels in net load, and ~130 MW of ADMIE's wind &
solar forecast stays unexplained (script 45). Can measured MV generation help the correction
model predict that offset better?

History: the model trains on everything before each test month, so the MV files must start
well before July 2022: run 44_resmv_download.py with START = "2021-01-01" first (it skips
the files you already have). Missing MV values are set to 0 with a flag column.

Timing: the RESMV file for day D is published on D+1 in the morning (seen: 09:50), so at
12:00 of D-1 the newest one covers D-2, the same delay as SCADA. Only D-2 and older are used.

Features added to the best model of 36 (ensemble Ridge + HGB, calendar + ADMIE inputs):
  mv_wind_d2, mv_hydro_d2, mv_chp_d2, mv_pv_d2   same hour, 2 days earlier (MW)
  mv_nonpv_daymean_d2, mv_hydro_daymean_d2       daily mean of D-2
  mv_nonpv_mean_2_8                              mean over D-8..D-2
Same walk-forward months, same choose / confirm split as 36.
"""


import numpy as np
import pandas as pd

from paths import PROJECT_DIR
from common import load_script


m36 = load_script("36_admie_error_model.py")
m45 = load_script("45_resmv_compare.py")
RESULTS = PROJECT_DIR / "results"
N_BOOT = 2000
SEED = 42


def mv_features(idx):
    M = m45.read_mv()
    at = lambda s, k: s.reindex(idx - pd.Timedelta(days=k)).to_numpy()
    day = idx.normalize()
    X = pd.DataFrame(index=idx)
    for c in ["wind", "hydro", "chp", "pv"]:
        X[f"mv_{c}_d2"] = at(M[c], 2)
    dm = M[["mv_nonpv", "hydro"]].groupby(M.index.normalize()).mean()
    X["mv_nonpv_daymean_d2"] = dm["mv_nonpv"].reindex(day - pd.Timedelta(days=2)).to_numpy()
    X["mv_hydro_daymean_d2"] = dm["hydro"].reindex(day - pd.Timedelta(days=2)).to_numpy()
    X["mv_nonpv_mean_2_8"] = np.nanmean(np.column_stack(
        [dm["mv_nonpv"].reindex(day - pd.Timedelta(days=k)).to_numpy() for k in range(2, 9)]), axis=1)
    print(f"  MV features: {X.notna().all(axis=1).mean():.0%} of hours complete "
          f"(MV files start {M.index.min().date()})")
    X["mv_missing"] = X.isna().any(axis=1).astype(int)      # 1 where an MV value is missing
    return X.fillna(0.0)


def ens(X, y, adm):
    r = m36.wf_model(X, y, adm, m36.ridge, fill_median=True)
    g = m36.wf_model(X, y, adm, m36.hgb_ae, fill_median=False)
    return (r + g) / 2


def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    y, adm, F, A, W, P = m36.build_features()
    MV = mv_features(y.index)
    print("Walk-forward (about a minute per model) ...")
    base = ens(pd.concat([F, A], axis=1), y, adm)
    plus = ens(pd.concat([F, A, MV], axis=1), y, adm)
    yy = y.reindex(base.index)
    rows = []
    for pname, p in (("whole walk-forward", (m36.WF_START, "2023-09-30")),
                     ("CHOOSE " + m36.CHOOSE[0][:7] + ".." + m36.CHOOSE[1][:7], m36.CHOOSE),
                     ("CONFIRM " + m36.CONFIRM[0][:7] + ".." + m36.CONFIRM[1][:7], m36.CONFIRM)):
        a, b, yt = m36.in_period(plus, p), m36.in_period(base, p), m36.in_period(yy, p)
        d, lo, hi, v = m36.boot_diff(a, b, yt, rng)
        rows.append({"period": pname, "MAE_without_MV": (b - yt).abs().mean(),
                     "MAE_with_MV": (a - yt).abs().mean(), "diff": d, "ci_lo": lo, "ci_hi": hi,
                     "verdict": v.replace("clearly BETTER", "MV features clearly help")
                                 .replace("clearly WORSE", "MV features clearly hurt")})
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "46_mv_features.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nOur correction model, with vs without distribution-network (MV) features, MW:")
    print(R.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
