"""
visualization.py
────────────────
All Plotly chart builders. Returns JSON-serialisable dicts for frontend.
FIX: xaxis/yaxis removed from LAYOUT_BASE to avoid duplicate keyword errors.
     Use fig.update_xaxes() / fig.update_yaxes() instead.
"""

import json
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Colour palette ──────────────────────────────────────────────────────────────
DARK_BG  = "#0a0e17"
CARD_BG  = "#111827"
GRID_CLR = "#1f2d3d"
CYAN     = "#00d4ff"
BLUE     = "#4a9eff"
RED      = "#ff4757"
GREEN    = "#39d353"
YELLOW   = "#ffd60a"
PURPLE   = "#a78bfa"
ORANGE   = "#ff8c00"
WHITE    = "#e6edf3"
MUTED    = "#8b949e"

# NOTE: xaxis and yaxis intentionally NOT in LAYOUT_BASE to avoid
#       "multiple values for keyword argument 'xaxis'" errors.
LAYOUT_BASE = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=DARK_BG,
    font=dict(color=WHITE, family="Inter, sans-serif", size=12),
    margin=dict(l=60, r=30, t=55, b=55),
    legend=dict(
        bgcolor="rgba(0,0,0,0.5)", bordercolor=GRID_CLR,
        borderwidth=1, font=dict(size=12)
    ),
    hovermode="x unified",
)

_AXIS_STYLE = dict(gridcolor=GRID_CLR, linecolor=GRID_CLR,
                   zerolinecolor=GRID_CLR, zeroline=False)


def _apply_axes(fig, rows=1, cols=1):
    """Apply consistent dark axis styling to all subplots."""
    fig.update_xaxes(**_AXIS_STYLE)
    fig.update_yaxes(**_AXIS_STYLE)


def _fig_json(fig) -> str:
    return json.dumps(fig.to_dict(), default=str)


# ── 1. ACTUAL vs BEST PREDICTED (2011-2015) ────────────────────────────────────
def chart_validation(val_years, actual, best_preds, best_model_name):
    fig = go.Figure()

    # Shaded error band between actual and predicted
    fig.add_trace(go.Scatter(
        x=val_years + val_years[::-1],
        y=actual + best_preds[::-1],
        fill="toself",
        fillcolor="rgba(74,158,255,0.06)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Error Band",
        hoverinfo="skip",
        showlegend=False,
    ))

    # Actual — solid bright blue
    fig.add_trace(go.Scatter(
        x=val_years, y=actual,
        mode="lines+markers",
        name="Actual Rainfall (Ground Truth)",
        line=dict(color=BLUE, width=3),
        marker=dict(size=10, color=BLUE,
                    line=dict(width=2, color=WHITE), symbol="circle"),
        hovertemplate="Year: %{x}<br>Actual: %{y:.1f} mm<extra></extra>",
    ))

    # Best model — dashed
    color = CYAN if best_model_name == "LSTM" else YELLOW
    fig.add_trace(go.Scatter(
        x=val_years, y=best_preds,
        mode="lines+markers",
        name=f"{best_model_name} Predicted",
        line=dict(color=color, width=2.5, dash="dash"),
        marker=dict(size=9, color=color,
                    line=dict(width=1.5, color=WHITE), symbol="diamond"),
        hovertemplate="Year: %{x}<br>Predicted: %{y:.1f} mm<extra></extra>",
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(
            text=f"Actual vs {best_model_name} Predicted — Validation 2011–2015",
            font=dict(size=15, color=WHITE)
        ),
        xaxis_title="Year",
        yaxis_title="Annual Rainfall (mm)",
        height=420,
    )
    _apply_axes(fig)
    # Override x-axis tick values to show integer years
    fig.update_xaxes(
        tickvals=val_years,
        ticktext=[str(y) for y in val_years],
        tickfont=dict(size=13),
        gridcolor=GRID_CLR, linecolor=GRID_CLR, zerolinecolor=GRID_CLR
    )
    return _fig_json(fig)


# ── 2. MODEL ERROR COMPARISON ──────────────────────────────────────────────────
def chart_model_comparison(rf_metrics, lstm_metrics=None):
    models, rmse_vals, mae_vals, r2_vals = [], [], [], []

    if lstm_metrics:
        models.append("LSTM")
        rmse_vals.append(lstm_metrics["rmse"])
        mae_vals.append(lstm_metrics["mae"])
        r2_vals.append(lstm_metrics["r2"])

    models.append("Random Forest")
    rmse_vals.append(rf_metrics["rmse"])
    mae_vals.append(rf_metrics["mae"])
    r2_vals.append(rf_metrics["r2"])

    bar_colors = [CYAN if m == "LSTM" else PURPLE for m in models]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["RMSE & MAE — Lower is Better",
                        "R² Score — Higher is Better"],
        horizontal_spacing=0.14
    )

    fig.add_trace(go.Bar(
        name="RMSE (mm)", x=models, y=rmse_vals,
        marker_color=bar_colors, width=0.32,
        text=[f"{v:.1f}" for v in rmse_vals],
        textposition="outside", textfont=dict(color=WHITE, size=12),
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        name="MAE (mm)", x=models, y=mae_vals,
        marker_color=[BLUE] * len(models), width=0.32,
        text=[f"{v:.1f}" for v in mae_vals],
        textposition="outside", textfont=dict(color=WHITE, size=12),
        opacity=0.8,
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        name="R² Score", x=models, y=r2_vals,
        marker_color=bar_colors, width=0.32,
        text=[f"{v:.4f}" for v in r2_vals],
        textposition="outside", textfont=dict(color=WHITE, size=12),
    ), row=1, col=2)

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Model Error Comparison — LSTM vs Random Forest",
                   font=dict(size=15, color=WHITE)),
        barmode="group",
        height=420,
    )
    _apply_axes(fig)
    return _fig_json(fig)


# ── 3. FUTURE FORECAST ─────────────────────────────────────────────────────────
def chart_future_forecast(forecast_years, predictions, upper_ci, lower_ci,
                           hist_mean, model_name):
    fig = go.Figure()

    # Confidence band
    fig.add_trace(go.Scatter(
        x=forecast_years + forecast_years[::-1],
        y=upper_ci + lower_ci[::-1],
        fill="toself",
        fillcolor="rgba(0,212,255,0.09)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% Confidence Interval",
        hoverinfo="skip",
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=forecast_years, y=predictions,
        mode="lines+markers",
        name=f"Forecast ({model_name})",
        line=dict(color=CYAN, width=3),
        marker=dict(size=8, color=CYAN, line=dict(width=2, color=WHITE)),
        hovertemplate="Year: %{x}<br>Forecast: %{y:.1f} mm<extra></extra>",
    ))

    # Historical mean reference
    fig.add_hline(
        y=hist_mean, line_dash="dot",
        line_color=MUTED, line_width=1.5,
        annotation_text=f"Historical Mean: {hist_mean:.0f} mm",
        annotation_font_color=MUTED,
        annotation_position="bottom right"
    )

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(
            text=f"Future Rainfall Forecast — {model_name} (up to {forecast_years[-1]})",
            font=dict(size=15, color=WHITE)
        ),
        xaxis_title="Year",
        yaxis_title="Rainfall (mm)",
        height=440,
    )
    _apply_axes(fig)
    return _fig_json(fig)


# ── 4. SCATTER CORRELATION ─────────────────────────────────────────────────────
def chart_scatter_correlation(actual, predicted, model_name):
    fig = go.Figure()

    lo = min(min(actual), min(predicted)) * 0.92
    hi = max(max(actual), max(predicted)) * 1.08

    # Perfect prediction line
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi],
        mode="lines",
        line=dict(color=MUTED, dash="dash", width=1.5),
        name="Perfect Prediction",
    ))

    # ±10% tolerance band
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo * 1.10, hi * 1.10],
        mode="lines", line=dict(color="rgba(57,211,83,0.0)"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo * 0.90, hi * 0.90],
        mode="lines", line=dict(color="rgba(57,211,83,0.0)"),
        fill="tonexty", fillcolor="rgba(57,211,83,0.07)",
        name="±10% Tolerance", hoverinfo="skip",
    ))

    # Data points
    fig.add_trace(go.Scatter(
        x=actual, y=predicted,
        mode="markers",
        marker=dict(size=13, color=GREEN, opacity=0.9,
                    line=dict(width=2, color=WHITE)),
        name=f"{model_name} Predictions",
        text=[f"Actual: {a:.1f} mm<br>Predicted: {p:.1f} mm<br>Error: {abs(a-p):.1f} mm"
              for a, p in zip(actual, predicted)],
        hovertemplate="%{text}<extra></extra>",
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text=f"Actual vs Predicted Correlation ({model_name})",
                   font=dict(size=15, color=WHITE)),
        xaxis_title="Actual Rainfall (mm)",
        yaxis_title="Predicted Rainfall (mm)",
        height=400,
    )
    _apply_axes(fig)
    return _fig_json(fig)


# ── 5. MONTHLY DISTRIBUTION ────────────────────────────────────────────────────
def chart_monthly_distribution(train_df):
    months = ["JAN","FEB","MAR","APR","MAY","JUN",
              "JUL","AUG","SEP","OCT","NOV","DEC"]
    means  = [float(train_df[m].mean()) for m in months]
    peak   = means.index(max(means))

    bar_colors = [
        CYAN if i == peak else (BLUE if means[i] >= 100 else "#1e3a5f")
        for i in range(len(months))
    ]

    fig = go.Figure(go.Bar(
        x=months, y=means,
        marker_color=bar_colors,
        text=[f"{v:.0f}" for v in means],
        textposition="outside",
        textfont=dict(color=WHITE, size=10),
        hovertemplate="Month: %{x}<br>Avg Rainfall: %{y:.1f} mm<extra></extra>",
    ))

    # Monsoon shading
    fig.add_vrect(
        x0="MAY", x1="SEP",
        fillcolor="rgba(0,212,255,0.05)",
        layer="below", line_width=0,
        annotation_text="Monsoon Season",
        annotation_position="top left",
        annotation_font_color=MUTED,
        annotation_font_size=10,
    )

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(
            text="Monthly Rainfall Distribution — Historical Average (1901–2010)",
            font=dict(size=15, color=WHITE)
        ),
        xaxis_title="Month",
        yaxis_title="Avg Rainfall (mm)",
        height=400,
    )
    _apply_axes(fig)
    return _fig_json(fig)


# ── 6. FLOOD RISK HEATMAP ──────────────────────────────────────────────────────
def chart_flood_heatmap(state_risk_data: list):
    if not state_risk_data:
        return None

    districts = [
        " ".join(w.capitalize() for w in d["district"].split())
        for d in state_risk_data
    ]
    risks  = [d["risk"]  for d in state_risk_data]
    labels = [d["label"] for d in state_risk_data]

    color_map  = {0: GREEN, 1: YELLOW, 2: ORANGE, 3: RED}
    bar_colors = [color_map.get(r, MUTED) for r in risks]

    fig = go.Figure(go.Bar(
        x=districts, y=risks,
        marker_color=bar_colors,
        text=labels,
        textposition="outside",
        textfont=dict(color=WHITE, size=10),
        customdata=labels,
        hovertemplate="<b>%{x}</b><br>Risk: %{customdata}<extra></extra>",
    ))

    layout = {**LAYOUT_BASE,
               "title": dict(text="District Flood Risk Overview (Recent Rainfall 2005–2015 vs Historical Mean)",
                             font=dict(size=15, color=WHITE)),
               "xaxis_title": "District",
               "height": 420,
               "margin": dict(l=60, r=30, t=55, b=90)}
    fig.update_layout(**layout)
    _apply_axes(fig)
    fig.update_xaxes(tickangle=-38, tickfont=dict(size=10),
                     gridcolor=GRID_CLR, linecolor=GRID_CLR, zerolinecolor=GRID_CLR)
    fig.update_yaxes(
        tickvals=[0, 1, 2, 3],
        ticktext=["Low", "Moderate", "High", "Severe"],
        gridcolor=GRID_CLR, linecolor=GRID_CLR, zerolinecolor=GRID_CLR,
    )
    return _fig_json(fig)


# ── 7. FEATURE IMPORTANCE ──────────────────────────────────────────────────────
def chart_feature_importance(feature_importance_list: list):
    if not feature_importance_list:
        return None

    name_map = {
        "ANNUAL_ROLL3": "3-Year Rolling Avg",
        "ANNUAL_LAG1":  "Previous Year Rainfall",
        "ANNUAL_LAG2":  "2 Years Ago Rainfall",
        "YEAR_NORM":    "Year (Time Trend)",
        "JUN": "June", "JUL": "July",   "AUG": "August",
        "SEP": "September", "OCT": "October", "NOV": "November",
        "JAN": "January",  "FEB": "February", "MAR": "March",
        "APR": "April",    "MAY": "May",       "DEC": "December",
    }

    feats  = [name_map.get(x["feature"], x["feature"])
               for x in feature_importance_list]
    scores = [x["importance"] for x in feature_importance_list]

    bar_colors = [
        CYAN if i == 0 else (BLUE if s > 0.10 else PURPLE)
        for i, s in enumerate(scores)
    ]

    fig = go.Figure(go.Bar(
        x=scores[::-1], y=feats[::-1],
        orientation="h",
        marker_color=bar_colors[::-1],
        text=[f"{s:.1%}" for s in scores[::-1]],
        textposition="outside",
        textfont=dict(color=WHITE, size=11),
        hovertemplate="Feature: %{y}<br>Importance: %{x:.1%}<extra></extra>",
    ))

    layout = {**LAYOUT_BASE,
               "title": dict(text="Top Factors Driving Predictions (Random Forest Importance)",
                             font=dict(size=15, color=WHITE)),
               "xaxis_title": "Importance Score",
               "height": 380,
               "margin": dict(l=170, r=60, t=55, b=50)}
    fig.update_layout(**layout)
    _apply_axes(fig)
    fig.update_xaxes(tickformat=".0%",
                     gridcolor=GRID_CLR, linecolor=GRID_CLR, zerolinecolor=GRID_CLR)
    return _fig_json(fig)
