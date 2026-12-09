from typing import Tuple
import copy
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from common import load_script, read
from paths import PROJECT_DIR, ADMIE_HOURLY, ADMIE_FEATURES


RESULTS = PROJECT_DIR / "results"

# 53's forecasts, scored on the same hours as the lstm
OTHERS_FILE = RESULTS / "53_predictions.csv.gz"
OTHERS = ["C2 + curtailment + weather", "C4 + curtailment, XGBoost"]

WF_START = "2024-04-01"
WF_END = "2026-10-01"

CHOOSE = ("2024-04-01", "2025-12-31")
CONFIRM = ("2026-01-01", "2026-10-31")

SEQ_LEN = 24
HIDDEN_SIZE = 32
NUM_LAYERS = 2
DROPOUT = 0.2

BATCH_SIZE = 32
EPOCHS = 100            # most epochs, early stopping usually ends sooner
LEARNING_RATE = 0.001

VAL_DAYS = 60           # last days of each training window, for early stopping
PATIENCE = 10           # epochs without a better validation loss before stopping

SEED = 42
N_SEEDS = 5             # models with different seeds, their errors are averaged
REFIT = True            # train again on the whole window for the epochs early stopping picked

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

BASE_FEATURES = [

    # Calendar
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",

    # Holidays and special periods
    "weekend",
    "holiday",
    "day_after_holiday",
    "day_before_holiday",
    "august_break",
    "summer_time",
    "holy_week",
    "easter_week",
    "xmas_period",
    "bridge_day",

    # Solar
    "sun_elevation",
    "sun_up",

    # ADMIE forecasts
    "admie",
    "admie_load",
    "admie_res",

    # Historical lags
    "lag_2d",
    "lag_7d",
    "mean_same_hour_2_8d",

    # Historical daily statistics
    "morning_mean_d8",
    "morning_mean_d2",
    "morning_change",
    "daily_mean_d2",
    "daily_min_d2",
    "daily_max_d2",
    "daily_std_d2",
    "midday_min_d2",

    # Historical demand and RES
    "load_scada_morning_mean_d2",
    "res_scada_morning_mean_d2",

    # Long-term trend
    "days_since_start",

    # weather observed at d-2, same hour (from 36)
    "temperature_2m_w_d2",
    "shortwave_radiation_mean_d2",
    "wind_speed_100m_windsites_d2",
    "cloud_cover_w_d2",

    "error_lag_2d",
    "error_lag_3d",
    "error_lag_7d",
    "error_mean_2_8d",
]

def load_data() -> Tuple[
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.DataFrame
]:

    print("\nLoading ADMIE data...", flush=True)

    m36 = load_script("36_admie_error_model.py")

    y, adm, F, A, W, P = m36.build_features()

    # Raw hourly ADMIE data
    h = read(ADMIE_HOURLY)

    if "timestamp_local" in h.columns:
        h["timestamp_local"] = pd.to_datetime(
            h["timestamp_local"],
            dayfirst=False
        )
        h = h.set_index("timestamp_local")

    h.index = pd.to_datetime(h.index)
    h = h.sort_index()

    # lags and daily statistics of 33 (F from 36 holds only the calendar)
    t = read(ADMIE_FEATURES)

    print("Existing features loaded.")
    print("Calendar:", F.shape)
    print("ADMIE:", A.shape)
    print("Weather:", W.shape)
    print("Hourly:", h.shape)

    # Positive error means ADMIE underestimated residual load.
    error = y - adm

    X = pd.concat(
        [F, A, W, t],
        axis=1
    )

    X = X.loc[:, ~X.columns.duplicated()]

    # Error = actual residual load - forecast residual load
    hourly_error = (
        h["residual_actual"] - h["residual_fc"]
    )

    # Ensure datetime index
    hourly_error.index = pd.to_datetime(
        hourly_error.index
    )

    # Historical errors only: D-2 onwards.
    for lag in [2, 3, 7]:

        X[f"error_lag_{lag}d"] = (
            hourly_error.reindex(
                X.index - pd.Timedelta(days=lag)
            ).to_numpy()
        )

    # Mean historical ADMIE error, D-2 to D-8
    historical_errors = np.column_stack([
        hourly_error.reindex(
            X.index - pd.Timedelta(days=k)
        ).to_numpy()
        for k in range(2, 9)
    ])

    X["error_mean_2_8d"] = np.nanmean(
        historical_errors,
        axis=1
    )

    # P contains actual weather for D (not available
    # at forecast issue time), so it is deliberately excluded.

    X = X.drop(
        columns=[
            "err_morning_d1",
            "target",
            "residual_actual",
            "residual_fc"
        ],
        errors="ignore"
    )

    available = [
        c for c in BASE_FEATURES
        if c in X.columns
    ]

    missing = [
        c for c in BASE_FEATURES
        if c not in X.columns
    ]

    # Add historical ADMIE error features
    error_features = [
        "error_lag_2d",
        "error_lag_3d",
        "error_lag_7d",
        "error_mean_2_8d"
    ]

    available = list(dict.fromkeys(available + error_features))

    X = X[available]

    X = X.sort_index()

    error = error.reindex(X.index)
    adm = adm.reindex(X.index)
    y = y.reindex(X.index)

    print("Feature matrix:", X.shape)
    print("Target error:", error.shape)
    print("ADMIE forecast:", adm.shape)
    print("Actual residual:", y.shape)
    print("Raw hourly data:", h.shape)

    print("\nFeatures used:")

    for c in X.columns:
        print("  ", c)

    if missing:
        print("\nMissing expected features:")
        for c in missing:
            print("  ", c)

    print("\nMissing values:")
    print(X.isna().sum().sort_values(ascending=False).head(10))

    print("\nDate range:")
    print(X.index.min(), "->", X.index.max())

    return X, error, adm, y, h

def create_daily_samples(X, error, adm, actual):

    X_days = []
    error_days = []
    adm_days = []
    actual_days = []
    timestamps = []
    days = []

    for day, positions in X.groupby(
        X.index.normalize()
    ).indices.items():

        positions = np.asarray(positions)

        group = X.iloc[positions]

        if len(group) != 24:
            continue

        idx = group.index

        if not (
            idx.to_series().diff().dropna()
            == pd.Timedelta(hours=1)
        ).all():
            continue

        if (
            error.iloc[positions].isna().any()
            or adm.iloc[positions].isna().any()
            or actual.iloc[positions].isna().any()
        ):
            continue

        X_days.append(group.to_numpy(dtype=np.float32))

        error_days.append(
            error.iloc[positions].to_numpy(dtype=np.float32)
        )

        adm_days.append(
            adm.iloc[positions].to_numpy(dtype=np.float32)
        )

        actual_days.append(
            actual.iloc[positions].to_numpy(dtype=np.float32)
        )

        timestamps.append(idx.to_numpy())

        days.append(day)

    return {
        "X": np.asarray(X_days, dtype=np.float32),
        "error": np.asarray(error_days, dtype=np.float32),
        "admie": np.asarray(adm_days, dtype=np.float32),
        "actual": np.asarray(actual_days, dtype=np.float32),
        "timestamps": np.asarray(timestamps),
        "days": pd.DatetimeIndex(days)
    }

# model
class ADMIE_LSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=32,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        out, _ = self.lstm(x)

        # Predict an error for each hour
        out = self.fc(out)

        return out.squeeze(-1)

# preprocessing
def prepare_fold(X_train, y_train, X_test):

    n_features = X_train.shape[-1]

    # Fit imputations using training data only.
    flat_train = X_train.reshape(-1, n_features)

    medians = np.nanmedian(flat_train, axis=0)

    medians = np.where(
        np.isfinite(medians),
        medians,
        0.0
    )

    def impute(X):

        X = X.copy()

        missing = np.isnan(X)

        X = np.where(
            missing,
            medians.reshape(1, 1, -1),
            X
        )

        return X

    X_train = impute(X_train)
    X_test = impute(X_test)

    # Feature scaling
    scaler_X = StandardScaler()

    X_train = scaler_X.fit_transform(
        X_train.reshape(-1, n_features)
    ).reshape(-1, SEQ_LEN, n_features)

    X_test = scaler_X.transform(
        X_test.reshape(-1, n_features)
    ).reshape(-1, SEQ_LEN, n_features)

    # Error scaling
    scaler_y = StandardScaler()

    y_train = scaler_y.fit_transform(
        y_train.reshape(-1, 1)
    ).reshape(-1, SEQ_LEN)

    return X_train, y_train, X_test, scaler_y

# train the model
def train_model(X_train, y_train, X_val=None, y_val=None, epochs=EPOCHS):

    model = ADMIE_LSTM(
        input_size=X_train.shape[-1],
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # absolute error, the same measure the scores and the trees use
    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # without validation days it simply trains for `epochs` epochs
    use_val = X_val is not None

    if use_val:
        X_val = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
        y_val = torch.tensor(y_val, dtype=torch.float32).to(DEVICE)

    best_loss = np.inf
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(epochs):

        model.train()

        losses = []

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(batch_X)

            loss = criterion(predictions, batch_y)

            loss.backward()

            # Stabilize recurrent-network training.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            losses.append(loss.item())

        if not use_val:
            continue

        # validation loss on the held-out last days
        model.eval()

        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1

        if (epoch + 1) % 10 == 0:
            print(
                f"    Epoch {epoch+1}/{EPOCHS}: "
                f"{np.mean(losses):.5f} | val {val_loss:.5f}"
            )

        if epoch + 1 - best_epoch >= PATIENCE:
            break

    if not use_val:
        return model, epochs

    # keep the weights of the best validation epoch
    model.load_state_dict(best_state)

    print(f"    best epoch {best_epoch}, val {best_loss:.5f}")

    return model, best_epoch

# monthly walk forward
def walk_forward(samples):

    X = samples["X"]
    y = samples["error"]

    adm = samples["admie"]
    actual = samples["actual"]

    days = samples["days"]
    timestamps = samples["timestamps"]

    predictions = []

    months = pd.date_range(
        WF_START,
        WF_END,
        freq="MS"
    )

    for month in months:

        next_month = month + pd.offsets.MonthBegin(1)

        # At D-1 noon, actuals are available only through D-2.
        # For a month-start forecast, exclude the previous
        # month's final day from the training labels.
        training_cutoff = month - pd.Timedelta(days=2)

        train_mask = days < training_cutoff

        test_mask = (
            (days >= month) &
            (days < next_month)
        )

        if train_mask.sum() < 180:
            print(f"Skipping {month}: insufficient training days.")
            continue

        if not test_mask.any():
            continue

        Xtr = X[train_mask]
        ytr = y[train_mask]

        Xte = X[test_mask]

        print(
            f"\nMonth: {month:%Y-%m} | "
            f"Train days: {len(Xtr)} | "
            f"Test days: {len(Xte)}"
        )

        # last VAL_DAYS of the training window are held out for early stopping
        Xfit, yfit = Xtr[:-VAL_DAYS], ytr[:-VAL_DAYS]
        Xval, yval = Xtr[-VAL_DAYS:], ytr[-VAL_DAYS:]

        # scalers are fit on Xfit only, validation and test are transformed with them
        Xfit, yfit, Xrest, scaler_y = prepare_fold(
            Xfit, yfit, np.concatenate([Xval, Xte])
        )

        Xval, Xte = Xrest[:VAL_DAYS], Xrest[VAL_DAYS:]

        yval = scaler_y.transform(
            yval.reshape(-1, 1)
        ).reshape(-1, SEQ_LEN)

        # for the refit, scalers are fit again on the whole window
        if REFIT:
            Xall, yall, Xte, scaler_y = prepare_fold(
                Xtr, ytr, X[test_mask]
            )

        Xte_tensor = torch.tensor(
            Xte,
            dtype=torch.float32
        ).to(DEVICE)

        # one model per seed, average of their predicted errors
        seed_predictions = []

        for k in range(N_SEEDS):

            set_seed(SEED + k)

            model, best_epoch = train_model(Xfit, yfit, Xval, yval)

            # the held-out days are the newest ones, so train again with them included
            if REFIT:
                set_seed(SEED + k)
                model, _ = train_model(Xall, yall, epochs=best_epoch)

            model.eval()

            with torch.no_grad():

                seed_predictions.append(
                    model(Xte_tensor).cpu().numpy()
                )

        predicted_error_scaled = np.mean(seed_predictions, axis=0)

        # Return error predictions to MW.
        predicted_error = scaler_y.inverse_transform(
            predicted_error_scaled.reshape(-1, 1)
        ).reshape(-1, SEQ_LEN)

        # ADMIE forecast + predicted correction.
        corrected = adm[test_mask] + predicted_error

        for i, day in enumerate(days[test_mask]):

            for hour in range(SEQ_LEN):

                predictions.append({

                    "timestamp_local": timestamps[
                        test_mask
                    ][i, hour],

                    "actual": actual[
                        test_mask
                    ][i, hour],

                    "admie": adm[
                        test_mask
                    ][i, hour],

                    "predicted_error": predicted_error[
                        i, hour
                    ],

                    "lstm_forecast": corrected[
                        i, hour
                    ]
                })

    return pd.DataFrame(predictions)

# eval
def metrics(frame):

    frame = frame.dropna()

    error = frame["forecast"] - frame["actual"]

    return {

        "MAE": mean_absolute_error(
            frame["actual"],
            frame["forecast"]
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                frame["actual"],
                frame["forecast"]
            )
        ),

        "Bias": error.mean(),

        "R2": 1 - (
            (error ** 2).sum() /
            ((frame["actual"] - frame["actual"].mean()) ** 2).sum()
        )
    }


def evaluate_period(predictions, period):

    start = pd.Timestamp(period[0])
    end = pd.Timestamp(period[1]) + pd.Timedelta(days=1)

    d = predictions.loc[
        (predictions.index >= start) &
        (predictions.index < end)
    ].copy()

    # only hours every model has, so the scores are comparable
    d = d.dropna()

    rows = {}

    names = ["admie", "lstm_forecast"] + [
        c for c in OTHERS if c in d.columns
    ]

    for name in names:

        frame = d[["actual", name]].rename(
            columns={name: "forecast"}
        )

        rows[name] = metrics(frame)

    return pd.DataFrame(rows).T

# main
def main():

    RESULTS.mkdir(exist_ok=True)

    print("Device:", DEVICE)

    result = load_data()

    print("DEBUG: load_data returned:", type(result))

    if result is None:
        raise RuntimeError("load_data() returned None")

    X, error, adm, actual, h = result

    samples = create_daily_samples(
        X,
        error,
        adm,
        actual
    )

    print("Daily samples:", len(samples["days"]))
    print("Input shape:", samples["X"].shape)
    print("Target shape:", samples["error"].shape)

    predictions = walk_forward(samples)

    predictions["timestamp_local"] = pd.to_datetime(
        predictions["timestamp_local"]
    )

    predictions = predictions.set_index(
        "timestamp_local"
    ).sort_index()

    predictions.to_csv(
        RESULTS / "58_lstm_predictions.csv.gz",
        compression="gzip"
    )

    # add 53's forecasts for the same hours (comparison only)
    if OTHERS_FILE.exists():

        others = read(OTHERS_FILE)

        for c in OTHERS:
            if c in others.columns:
                predictions[c] = others[c].reindex(
                    predictions.index
                )

    # CHOOSE
    choose = evaluate_period(
        predictions, CHOOSE
    )

    choose.to_csv(
        RESULTS / "58_lstm_choose.csv"
    )

    print("\nCHOOSE: April 2024 - December 2025")
    print(choose.round(2))

    # CONFIRM
    confirm = evaluate_period(
        predictions, CONFIRM
    )

    confirm.to_csv(
        RESULTS / "58_lstm_confirm.csv"
    )

    print("\nCONFIRM: January - October 2026")
    print(confirm.round(2))

    print("\nSaved LSTM results.")

if __name__ == "__main__":
    print("Starting main...", flush=True)
    main()
    print("LSTM SCRIPT FINISHED", flush=True)

