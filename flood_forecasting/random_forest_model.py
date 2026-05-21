"""random_forest_model.py — Random Forest regressor for rainfall prediction."""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import MODEL_DIR, RF_PARAMS

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RF_PATH     = MODEL_DIR / "random_forest.pkl"
RF_SCALER   = MODEL_DIR / "rf_scaler.pkl"


def train_rf(X_train, y_train):
    scaler  = MinMaxScaler()
    Xs      = scaler.fit_transform(X_train)
    model   = RandomForestRegressor(**RF_PARAMS)
    model.fit(Xs, y_train)
    joblib.dump(model,  RF_PATH)
    joblib.dump(scaler, RF_SCALER)
    print(f"[RF] Trained → {RF_PATH}")
    return model, scaler


def load_rf():
    if RF_PATH.exists() and RF_SCALER.exists():
        return joblib.load(RF_PATH), joblib.load(RF_SCALER)
    return None, None


def predict_rf(model, scaler, X):
    Xs = scaler.transform(X)
    return model.predict(Xs)


def evaluate_rf(model, scaler, X_val, y_val):
    preds = predict_rf(model, scaler, X_val)
    rmse  = float(np.sqrt(mean_squared_error(y_val, preds)))
    mae   = float(mean_absolute_error(y_val, preds))
    r2    = float(r2_score(y_val, preds))
    return {"rmse": rmse, "mae": mae, "r2": r2, "predictions": preds.tolist()}


def get_feature_importance(model, feature_cols):
    imp = model.feature_importances_
    return sorted(zip(feature_cols, imp), key=lambda x: x[1], reverse=True)
