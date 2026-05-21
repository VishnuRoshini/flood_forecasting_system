"""
train.py
────────
Full training pipeline:
  1. Load/generate data (1901-2015)
  2. Train RF on 1901-2010
  3. Train LSTM on 1901-2010
  4. Validate on 2011-2015
  5. Compare models, save best
  6. Cache per state/district results
"""

import json
import numpy as np
from config import MODEL_DIR, TRAIN_END_YEAR, VALID_START, VALID_END
from preprocess import load_data, get_train_data, get_validation_data, prepare_features
from random_forest_model import train_rf, predict_rf, evaluate_rf
from lstm_model import train_lstm, predict_lstm, evaluate_lstm
from evaluation import compare_models, save_eval_results, get_flood_risk

MODEL_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = MODEL_DIR / "train_cache.json"


def _load_cache():
    if CACHE_PATH.exists():
        with open(CACHE_PATH) as f:
            return json.load(f)
    return {}


def _save_cache(cache):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def run_training(state: str, district: str, force: bool = False) -> dict:
    """
    Full pipeline for a state/district pair.
    Results are cached so repeat calls are instant.
    """
    cache = _load_cache()
    key   = f"{state}|{district}"

    if key in cache and not force:
        print(f"[train] Cache hit for {state}/{district}")
        return cache[key]

    print(f"[train] Training for {state} / {district}")

    # ── Data ─────────────────────────────────────────────────────────────────
    df       = load_data()
    train_df = get_train_data(df, state, district)
    val_df   = get_validation_data(df, state, district)

    if train_df.empty or val_df.empty:
        return {"error": f"No data for {state}/{district}"}

    X_train, y_train, fcols = prepare_features(train_df)
    X_val,   y_val,   _     = prepare_features(val_df)
    train_annual = train_df["ANNUAL"].values
    val_annual   = val_df["ANNUAL"].values
    hist_mean    = float(train_df["ANNUAL"].mean())
    hist_std     = float(train_df["ANNUAL"].std())

    val_years = val_df["YEAR"].tolist()

    # ── RF ────────────────────────────────────────────────────────────────────
    print("[train] Training Random Forest ...")
    rf_model, rf_scaler = train_rf(X_train, y_train)
    rf_eval    = evaluate_rf(rf_model, rf_scaler, X_val, y_val)
    rf_preds   = rf_eval.pop("predictions")
    rf_metrics = rf_eval
    rf_metrics["accuracy"] = round(max(0.0, min(100.0, 100.0 - (rf_metrics["rmse"] / max(hist_mean, 1.0)) * 100.0)), 2)
    print(f"[train] RF  RMSE={rf_metrics['rmse']:.2f}  R2={rf_metrics['r2']:.4f}  Accuracy={rf_metrics['accuracy']:.1f}%")

    # ── LSTM ──────────────────────────────────────────────────────────────────
    print("[train] Training LSTM ...")
    lstm_model, lstm_scaler, _ = train_lstm(train_annual)
    lstm_metrics = None
    lstm_preds   = []

    if lstm_model is not None:
        lstm_eval = evaluate_lstm(lstm_model, lstm_scaler, train_annual, val_annual)
        if lstm_eval:
            lstm_preds   = lstm_eval.pop("predictions")
            lstm_metrics = lstm_eval
            lstm_metrics["accuracy"] = round(max(0.0, min(100.0, 100.0 - (lstm_metrics["rmse"] / max(hist_mean, 1.0)) * 100.0)), 2)
            print(f"[train] LSTM RMSE={lstm_metrics['rmse']:.2f}  R2={lstm_metrics['r2']:.4f}  Accuracy={lstm_metrics['accuracy']:.1f}%")

    # ── Compare ───────────────────────────────────────────────────────────────
    comparison = compare_models(rf_metrics, lstm_metrics)
    best_name  = comparison["best_model"]
    justification = comparison.get("justification", "")
    print(f"[train] Best model: {best_name}")

    # ── Save best model tag ───────────────────────────────────────────────────
    meta = {"best_model": best_name, "state": state, "district": district}
    with open(MODEL_DIR / "best_model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ── Latest prediction from best model ─────────────────────────────────────
    best_preds_list = lstm_preds if best_name == "LSTM" and lstm_preds else rf_preds
    latest_pred = float(np.mean(best_preds_list[-2:]))

    best_metrics = lstm_metrics if best_name == "LSTM" and lstm_metrics else rf_metrics
    best_model_accuracy = best_metrics.get("accuracy", 0.0)

    flood_risk = get_flood_risk(latest_pred, hist_mean, hist_std)

    # ── Feature importance for RF ──────────────────────────────────────────────
    rf_feature_importance = []
    try:
        importances = rf_model.feature_importances_
        rf_feature_importance = sorted(
            [{"feature": f, "importance": round(float(v), 4)}
             for f, v in zip(fcols, importances)],
            key=lambda x: x["importance"], reverse=True
        )[:8]  # top 8
    except Exception:
        pass

    # ── Assemble result ───────────────────────────────────────────────────────
    result = {
        "state":      state,
        "district":   district,
        "val_years":  val_years,
        "actual":     val_annual.tolist(),
        "rf_preds":   [round(v, 2) for v in rf_preds],
        "lstm_preds": [round(v, 2) for v in lstm_preds] if lstm_preds else [],
        "rf_metrics":   {k: round(v, 4) for k, v in rf_metrics.items()},
        "lstm_metrics": {k: round(v, 4) for k, v in lstm_metrics.items()} if lstm_metrics else {},
        "best_model":   best_name,
        "best_model_accuracy": best_model_accuracy,
        "hist_mean":    round(hist_mean, 2),
        "hist_std":     round(hist_std, 2),
        "flood_risk":   flood_risk,
        "latest_pred":  round(latest_pred, 2),
        "justification": justification,
        "rf_feature_importance": rf_feature_importance,
    }

    save_eval_results(comparison, state, district)
    cache[key] = result
    _save_cache(cache)
    return result
