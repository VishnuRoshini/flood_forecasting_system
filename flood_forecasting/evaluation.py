"""
evaluation.py
─────────────
Model comparison, best-model selection, justification text and persistence.
"""

import json
import numpy as np
from config import MODEL_DIR

RESULTS_PATH   = MODEL_DIR / "eval_results.json"
BEST_META_PATH = MODEL_DIR / "best_model_meta.json"


def compare_models(rf_metrics: dict, lstm_metrics: dict | None) -> dict:
    """
    Returns a dict describing which model is best based on RMSE.
    Also generates a human-readable justification paragraph.
    """
    candidates = {"Random Forest": rf_metrics}
    if lstm_metrics is not None:
        candidates["LSTM"] = lstm_metrics

    best_name = min(candidates, key=lambda k: candidates[k]["rmse"])
    worst_name = [k for k in candidates if k != best_name][0] if len(candidates) > 1 else None

    # ── Build justification ────────────────────────────────────────────────────
    bm = candidates[best_name]
    justification = _build_justification(best_name, bm, candidates, worst_name)

    results = {
        "models":       candidates,
        "best_model":   best_name,
        "justification": justification,
        "summary": {
            name: {
                "rmse": round(m["rmse"], 4),
                "mae":  round(m["mae"],  4),
                "r2":   round(m["r2"],   4),
            }
            for name, m in candidates.items()
        },
    }
    return results


def _build_justification(best_name, bm, candidates, worst_name):
    """Build a plain-English explanation of why the best model won."""
    rmse = bm["rmse"]
    mae  = bm["mae"]
    r2   = bm["r2"]

    # r2 quality label
    if r2 >= 0.85:
        r2_label = "excellent"
    elif r2 >= 0.65:
        r2_label = "good"
    elif r2 >= 0.40:
        r2_label = "moderate"
    elif r2 >= 0.10:
        r2_label = "fair"
    else:
        r2_label = "low"

    if best_name == "Random Forest":
        reason = (
            "Random Forest excels on this district because it uses 110 years of "
            "feature-rich data (monthly rainfall, lag values, rolling means, year index) "
            "across 200 decision trees that vote to cancel out noise. "
            "Unlike LSTM which needs long uninterrupted sequences to learn temporal patterns, "
            "Random Forest generalises well even when the rainfall series has irregular spikes, "
            "which is typical for Indian monsoonal districts."
        )
    else:
        reason = (
            "LSTM (Long Short-Term Memory) excels here because this district's rainfall "
            "follows a strong multi-year memory pattern — wet years tend to be followed by "
            "wetter years and vice versa. The LSTM's gating mechanism captures these "
            "long-range dependencies far better than Random Forest's feature-based approach, "
            "making it the superior model for this specific time-series."
        )

    margin_text = ""
    if worst_name and worst_name in candidates:
        wm = candidates[worst_name]
        rmse_diff  = abs(wm["rmse"] - rmse)
        pct_better = (rmse_diff / wm["rmse"]) * 100 if wm["rmse"] > 0 else 0
        margin_text = (
            f" It outperforms {worst_name} by {pct_better:.1f}% on RMSE "
            f"({rmse:.1f} mm vs {wm['rmse']:.1f} mm)."
        )

    return (
        f"{best_name} was automatically selected as the best model for this district "
        f"with an RMSE of {rmse:.2f} mm, MAE of {mae:.2f} mm and an R\u00b2 score of {r2:.4f} "
        f"({r2_label} fit).{margin_text} "
        f"{reason}"
    )


def save_eval_results(results: dict, state: str, district: str):
    key = f"{state}|{district}"
    existing = {}
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            existing = json.load(f)
    existing[key] = results
    with open(RESULTS_PATH, "w") as f:
        json.dump(existing, f, indent=2)


def load_eval_results(state: str, district: str) -> dict | None:
    key = f"{state}|{district}"
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            data = json.load(f)
        return data.get(key)
    return None


def get_flood_risk(predicted_rainfall_mm: float, historical_mean: float, historical_std: float | None = None) -> dict:
    historical_mean = max(historical_mean, 1.0)
    ratio = predicted_rainfall_mm / historical_mean

    if ratio < 0.80:
        level, color, label, desc = (
            "low", "success", "Low Risk",
            "Predicted rainfall is well below the district's long-term average. Flood risk is minimal."
        )
    elif ratio < 1.15:
        level, color, label, desc = (
            "moderate", "warning", "Moderate Risk",
            "Predicted rainfall is close to normal. Maintain standard flood preparedness."
        )
    elif ratio < 1.35:
        level, color, label, desc = (
            "high", "danger", "High Risk",
            "Predicted rainfall is significantly above average. Localised flooding is likely."
        )
    else:
        level, color, label, desc = (
            "severe", "danger", "Severe Risk",
            "Predicted rainfall is far above normal. Major flood alert is advised."
        )

    return {
        "level":           level,
        "color":           color,
        "label":           label,
        "description":     desc,
        "ratio":           round(ratio, 3),
        "predicted_mm":    round(predicted_rainfall_mm, 2),
        "historical_mean": round(historical_mean, 2),
        "historical_std":  round(historical_std, 2) if historical_std is not None else None,
    }
