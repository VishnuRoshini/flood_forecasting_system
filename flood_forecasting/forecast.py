"""
forecast.py
───────────
Proper autoregressive future rainfall forecasting.

FIX: Old code used raw 5-year linear trend which compounded to absurd values.
NEW: RF forecasting creates proper feature vectors rolling forward year-by-year,
     with gradual mean-reversion so predictions stay realistic.
"""

import numpy as np
from config import MODEL_DIR, LSTM_PARAMS, VALID_END
from lstm_model import load_lstm, predict_lstm
from random_forest_model import load_rf, predict_rf
from preprocess import load_data, get_train_data, get_validation_data, prepare_features

MONTHS = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]


def forecast_future(state: str, district: str, target_year: int,
                    best_model: str = "LSTM") -> dict:
    """
    Forecast annual rainfall from VALID_END+1 up to target_year.
    Uses proper autoregressive feature building so RF forecasts are realistic.
    """
    df           = load_data()
    train_df     = get_train_data(df, state, district)
    all_known_df = (df[(df["STATE"] == state) & (df["DISTRICT"] == district) &
                       (df["YEAR"] <= VALID_END)]
                    .sort_values("YEAR"))

    annual_known = all_known_df["ANNUAL"].values
    hist_mean    = float(train_df["ANNUAL"].mean())
    hist_std     = float(train_df["ANNUAL"].std())

    # Monthly proportions (used to build synthetic feature vectors for future years)
    monthly_means = np.array([float(train_df[m].mean()) for m in MONTHS])
    monthly_props = monthly_means / monthly_means.sum()   # fractions summing to 1

    forecast_years = list(range(VALID_END + 1, target_year + 1))
    n_steps = len(forecast_years)

    if n_steps <= 0:
        return {"error": f"Target year must be after {VALID_END}"}

    preds = None

    # ── LSTM path ─────────────────────────────────────────────────────────────
    if best_model == "LSTM":
        lstm_model, lstm_scaler = load_lstm()
        if lstm_model is not None:
            preds = predict_lstm(lstm_model, lstm_scaler, annual_known, n_steps)

    # ── RF autoregressive path (also used as fallback) ─────────────────────────
    if preds is None:
        rf_model, rf_scaler = load_rf()
        if rf_model is not None and rf_scaler is not None:
            preds = _rf_autoregressive_forecast(
                rf_model, rf_scaler,
                annual_known, monthly_props,
                forecast_years, hist_mean, hist_std
            )

    # ── Last resort: historical mean with natural noise ────────────────────────
    if preds is None:
        rng = np.random.default_rng(42)
        preds = hist_mean + rng.normal(0, hist_std * 0.15, n_steps)
        preds = np.clip(preds, 50, None)

    # Confidence interval (widens slightly over time)
    ci_spread = hist_std * 0.45
    ci_factor = np.linspace(1.0, 1.6, n_steps)
    upper = (preds + ci_spread * ci_factor).tolist()
    lower = (preds - ci_spread * ci_factor).tolist()
    lower = [max(50.0, v) for v in lower]

    return {
        "forecast_years": forecast_years,
        "predictions":    [round(float(v), 2) for v in preds],
        "upper_ci":       [round(v, 2) for v in upper],
        "lower_ci":       [round(v, 2) for v in lower],
        "hist_mean":      round(hist_mean, 2),
        "target_year":    target_year,
        "model_used":     best_model,
    }


def _rf_autoregressive_forecast(rf_model, rf_scaler,
                                 annual_known, monthly_props,
                                 forecast_years, hist_mean, hist_std):
    """
    Roll the RF model forward year-by-year using its own predictions as inputs.
    Each year:
      1. Estimate monthly values = monthly_props × expected_annual
      2. Build the full feature vector with proper lag & roll values
      3. Predict annual rainfall
      4. Apply mild mean-reversion so long-range forecasts stay realistic
    """
    n_steps       = len(forecast_years)
    extended      = list(annual_known)        # grows as we predict
    future_preds  = []

    for i, yr in enumerate(forecast_years):
        lag1   = extended[-1]
        lag2   = extended[-2] if len(extended) >= 2 else hist_mean
        roll3  = float(np.mean(extended[-3:])) if len(extended) >= 3 else hist_mean
        year_norm = (yr - 1901) / 114.0

        # Expected annual ≈ blend of roll3 and hist_mean (prevents long-run drift)
        blend_w     = min(0.08 * i, 0.35)    # up to 35% weight on hist_mean
        expected_yr = roll3 * (1 - blend_w) + hist_mean * blend_w

        # Synthetic monthly breakdown
        monthly_est = monthly_props * expected_yr

        # Full feature vector: 12 months + lag1 + lag2 + roll3 + year_norm
        feat = np.array(
            list(monthly_est) + [lag1, lag2, roll3, year_norm],
            dtype="float32"
        ).reshape(1, -1)

        pred = float(predict_rf(rf_model, rf_scaler, feat))

        # Clip to sensible range: never below 10 % of mean, never above 3× mean
        pred = float(np.clip(pred, hist_mean * 0.10, hist_mean * 3.0))

        future_preds.append(pred)
        extended.append(pred)

    return np.array(future_preds)
