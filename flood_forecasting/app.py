"""
app.py - FloodSense Flask Application — with Auth
"""
import os
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_cors import CORS
from datetime import timedelta
import json, traceback

from config import Config, STATES_DISTRICTS, MODEL_DIR
from preprocess import load_data, get_train_data, get_validation_data
from train import run_training
from forecast import forecast_future
from evaluation import get_flood_risk
from visualization import (
    chart_validation, chart_model_comparison, chart_future_forecast,
    chart_scatter_correlation, chart_monthly_distribution,
    chart_flood_heatmap, chart_feature_importance
)
from database import init_db
from auth import auth_bp, login_required

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config.from_object(Config)
app.secret_key = os.environ.get("SECRET_KEY", "floodsense-secret-key-2024-xyz")
app.permanent_session_lifetime = timedelta(days=7)

CORS(app)

# Register auth blueprint
app.register_blueprint(auth_bp)

# Ensure DB exists
init_db()

# Pre-load dataset
_df = None
def get_df():
    global _df
    if _df is None:
        _df = load_data()
    return _df


# ─────────────────────────────────────────────────────────────────────────────
# PAGES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
@login_required
def index():
    states = sorted(STATES_DISTRICTS.keys())
    user_name = session.get("user_name", "User")
    return render_template("index.html", states=states, user_name=user_name)


# ─────────────────────────────────────────────────────────────────────────────
# API — Dropdowns
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/districts")
@login_required
def api_districts():
    state = request.args.get("state", "").upper()
    districts = sorted(STATES_DISTRICTS.get(state, []))
    return jsonify({"districts": districts})


# ─────────────────────────────────────────────────────────────────────────────
# API — Main Prediction
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    try:
        body     = request.get_json(force=True)
        state    = body.get("state", "").upper()
        district = body.get("district", "").upper()
        force    = body.get("force", False)

        if not state or not district:
            return jsonify({"error": "State and district are required"}), 400

        result = run_training(state, district, force=force)
        if "error" in result:
            return jsonify(result), 400

        df       = get_df()
        train_df = get_train_data(df, state, district)

        best_preds = (
            result["lstm_preds"] if result["best_model"] == "LSTM" and result["lstm_preds"]
            else result["rf_preds"]
        )

        val_chart = chart_validation(
            result["val_years"], result["actual"],
            best_preds, result["best_model"]
        )
        cmp_chart  = chart_model_comparison(result["rf_metrics"], result.get("lstm_metrics"))
        scatter    = chart_scatter_correlation(result["actual"], best_preds, result["best_model"])
        monthly    = chart_monthly_distribution(train_df)

        fi_chart = None
        if result.get("rf_feature_importance"):
            fi_chart = chart_feature_importance(result["rf_feature_importance"])

        return jsonify({
            "state":         state,
            "district":      district,
            "best_model":    result["best_model"],
            "best_model_accuracy": result.get("best_model_accuracy", None),
            "rf_metrics":    result["rf_metrics"],
            "lstm_metrics":  result.get("lstm_metrics", {}),
            "latest_pred":   result["latest_pred"],
            "hist_mean":     result["hist_mean"],
            "hist_std":      result.get("hist_std", 0),
            "flood_risk":    result["flood_risk"],
            "val_years":     result["val_years"],
            "actual":        result["actual"],
            "rf_preds":      result["rf_preds"],
            "lstm_preds":    result.get("lstm_preds", []),
            "justification": result.get("justification", ""),
            "rf_feature_importance": result.get("rf_feature_importance", []),
            "charts": {
                "validation":         val_chart,
                "comparison":         cmp_chart,
                "scatter":            scatter,
                "monthly":            monthly,
                "feature_importance": fi_chart,
            }
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# API — Future Forecast
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/forecast", methods=["POST"])
@login_required
def api_forecast():
    try:
        body        = request.get_json(force=True)
        state       = body.get("state", "").upper()
        district    = body.get("district", "").upper()
        target_year = int(body.get("target_year", 2030))
        best_model  = body.get("best_model", "Random Forest")

        if target_year < 2016 or target_year > 2050:
            return jsonify({"error": "Target year must be between 2016 and 2050"}), 400

        fc = forecast_future(state, district, target_year, best_model)
        if "error" in fc:
            return jsonify(fc), 400

        df        = get_df()
        train_df  = get_train_data(df, state, district)
        hist_mean = float(train_df["ANNUAL"].mean())
        hist_std  = float(train_df["ANNUAL"].std())

        f_chart = chart_future_forecast(
            fc["forecast_years"], fc["predictions"],
            fc["upper_ci"], fc["lower_ci"],
            hist_mean, best_model
        )

        final_pred = fc["predictions"][-1] if fc["predictions"] else hist_mean
        flood_risk = get_flood_risk(final_pred, hist_mean, hist_std)

        return jsonify({
            "forecast_years": fc["forecast_years"],
            "predictions":    fc["predictions"],
            "upper_ci":       fc["upper_ci"],
            "lower_ci":       fc["lower_ci"],
            "target_year":    target_year,
            "model_used":     best_model,
            "flood_risk":     flood_risk,
            "chart":          f_chart,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# API — Heatmap
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/heatmap", methods=["POST"])
@login_required
def api_heatmap():
    try:
        body      = request.get_json(force=True)
        state     = body.get("state", "").upper()
        districts = STATES_DISTRICTS.get(state, [])
        df        = get_df()
        rows      = []
        risk_map  = {"low": 0, "moderate": 1, "high": 2, "severe": 3}

        for district in districts[:18]:
            sub = df[(df["STATE"] == state) & (df["DISTRICT"] == district)]
            if sub.empty:
                continue
            hist_mean = float(sub["ANNUAL"].mean())
            hist_std  = float(sub["ANNUAL"].std())
            recent    = float(sub[sub["YEAR"] >= 2005]["ANNUAL"].mean())
            risk      = get_flood_risk(recent, hist_mean, hist_std)
            rows.append({
                "state":    state,
                "district": district,
                "risk":     risk_map.get(risk["level"], 0),
                "label":    risk["label"],
            })

        heatmap = chart_flood_heatmap(rows)
        return jsonify({"chart": heatmap})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# API — Health
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/health")
def health():
    from lstm_model import TF_OK
    return jsonify({
        "status":     "ok",
        "tf_ready":   TF_OK,
        "data_ready": (MODEL_DIR.parent / "data" / "rainfall_india.csv").exists(),
        "user":       session.get("user_name", None),
    })


if __name__ == "__main__":
    print("\nFloodSense starting ...  http://127.0.0.1:5000\n")
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
