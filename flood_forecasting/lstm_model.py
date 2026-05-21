"""lstm_model.py — LSTM model for rainfall time-series forecasting."""

import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import MODEL_DIR, LSTM_PARAMS

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LSTM_PATH   = MODEL_DIR / "lstm_model.h5"
LSTM_SCALER = MODEL_DIR / "lstm_scaler.pkl"

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping
    TF_OK = True
except Exception:
    TF_OK = False
    print("[LSTM] TensorFlow unavailable — using RF fallback.")


def _make_sequences(data: np.ndarray, timesteps: int):
    X, y = [], []
    for i in range(timesteps, len(data)):
        X.append(data[i - timesteps:i])
        y.append(data[i])
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")


def train_lstm(annual_series: np.ndarray):
    """Train on 1-D annual rainfall series."""
    if not TF_OK:
        return None, None, None

    ts      = LSTM_PARAMS["timesteps"]
    scaler  = MinMaxScaler()
    scaled  = scaler.fit_transform(annual_series.reshape(-1, 1))

    X, y = _make_sequences(scaled.flatten(), ts)
    X    = X.reshape(X.shape[0], ts, 1)

    model = Sequential([
        Input(shape=(ts, 1)),
        LSTM(LSTM_PARAMS["units"], return_sequences=True),
        Dropout(LSTM_PARAMS["dropout"]),
        LSTM(LSTM_PARAMS["units"] // 2),
        Dropout(LSTM_PARAMS["dropout"]),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse",
                  metrics=["mae"])

    cb = EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)
    history = model.fit(
        X, y,
        epochs     = LSTM_PARAMS["epochs"],
        batch_size = LSTM_PARAMS["batch_size"],
        validation_split = 0.15,
        callbacks  = [cb],
        verbose    = 0,
    )

    model.save(str(LSTM_PATH))
    joblib.dump(scaler, LSTM_SCALER)
    print(f"[LSTM] Trained → {LSTM_PATH}  ({len(history.history['loss'])} epochs)")
    return model, scaler, history


def load_lstm():
    if not TF_OK:
        return None, None
    if LSTM_PATH.exists() and LSTM_SCALER.exists():
        try:
            m = load_model(str(LSTM_PATH))
            s = joblib.load(LSTM_SCALER)
            return m, s
        except Exception as e:
            print(f"[LSTM] Load error: {e}")
    return None, None


def predict_lstm(model, scaler, seed_series: np.ndarray, n_steps: int):
    """
    Multi-step forecast.
    seed_series: last `timesteps` known annual values (unscaled).
    Returns unscaled predictions (length = n_steps).
    """
    if not TF_OK or model is None:
        return None

    ts      = LSTM_PARAMS["timesteps"]
    scaled  = scaler.transform(seed_series.reshape(-1, 1)).flatten()
    window  = list(scaled[-ts:])
    preds   = []

    for _ in range(n_steps):
        inp  = np.array(window[-ts:], dtype="float32").reshape(1, ts, 1)
        out  = model.predict(inp, verbose=0)[0, 0]
        preds.append(out)
        window.append(out)

    preds_inv = scaler.inverse_transform(
        np.array(preds, dtype="float32").reshape(-1, 1)
    ).flatten()
    return preds_inv


def evaluate_lstm(model, scaler, train_series: np.ndarray, val_series: np.ndarray):
    """Use train tail as seed, forecast len(val_series) steps."""
    ts  = LSTM_PARAMS["timesteps"]
    seed = train_series[-ts:]
    n   = len(val_series)
    preds = predict_lstm(model, scaler, seed, n)
    if preds is None:
        return None

    rmse = float(np.sqrt(mean_squared_error(val_series, preds)))
    mae  = float(mean_absolute_error(val_series, preds))
    r2   = float(r2_score(val_series, preds))
    return {"rmse": rmse, "mae": mae, "r2": r2, "predictions": preds.tolist()}
