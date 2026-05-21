/* ═══════════════════════════════════════════════════════════
   FloodSense — main.js
   AJAX · Charts · UI logic
═══════════════════════════════════════════════════════════ */

"use strict";

// ── State ─────────────────────────────────────────────────────────────────────
const APP = {
  currentState:    null,
  currentDistrict: null,
  bestModel:       "LSTM",
  forecastYear:    2030,
  chartLayout: {
    paper_bgcolor: "#111827",
    plot_bgcolor:  "#0a0e17",
    font: { color: "#e6edf3", family: "IBM Plex Mono, monospace", size: 12 },
    margin: { l: 55, r: 20, t: 45, b: 45 },
    xaxis: { gridcolor: "#1f2d3d", linecolor: "#1f2d3d", zerolinecolor: "#1f2d3d" },
    yaxis: { gridcolor: "#1f2d3d", linecolor: "#1f2d3d", zerolinecolor: "#1f2d3d" },
    legend: { bgcolor: "rgba(0,0,0,0.5)", bordercolor: "#1f2d3d", borderwidth: 1 },
    hovermode: "x unified",
  },
};

const plotlyConfig = {
  responsive: true,
  displayModeBar: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["sendDataToCloud", "lasso2d"],
};

// ── DOM refs ──────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const stateSelect    = $("stateSelect");
const districtSelect = $("districtSelect");
const forecastSlider = $("forecastSlider");
const forecastVal    = $("forecastVal");
const loadingOverlay = $("loadingOverlay");
const loadingStep    = $("loadingStep");

// ── Clock ─────────────────────────────────────────────────────────────────────
function updateClock() {
  const el = $("liveClock");
  if (el) el.textContent = new Date().toLocaleTimeString("en-IN");
}
setInterval(updateClock, 1000);
updateClock();

// ── Forecast slider ───────────────────────────────────────────────────────────
if (forecastSlider) {
  forecastSlider.addEventListener("input", () => {
    APP.forecastYear = parseInt(forecastSlider.value);
    forecastVal.textContent = APP.forecastYear;
  });
}

// ── State → District cascade ──────────────────────────────────────────────────
if (stateSelect) {
  stateSelect.addEventListener("change", async () => {
    const state = stateSelect.value;
    districtSelect.innerHTML = '<option value="">Loading…</option>';
    if (!state) return;

    const res  = await fetch(`/api/districts?state=${encodeURIComponent(state)}`);
    const data = await res.json();

    districtSelect.innerHTML = '<option value="">Select District</option>';
    (data.districts || []).forEach(d => {
      const opt = document.createElement("option");
      opt.value = d; opt.textContent = d;
      districtSelect.appendChild(opt);
    });
  });
}

// ── Toast ─────────────────────────────────────────────────────────────────────
function toast(msg, type = "info") {
  const c = $("toastContainer");
  if (!c) return;
  const el = document.createElement("div");
  el.className = `toast-msg ${type}`;
  el.textContent = msg;
  c.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

// ── Show loading ──────────────────────────────────────────────────────────────
const STEPS = [
  "Initialising pipeline…",
  "Loading 1901–2010 training data…",
  "Training Random Forest model…",
  "Training LSTM neural network…",
  "Validating on 2011–2015 data…",
  "Comparing model accuracy…",
  "Selecting best model…",
  "Generating charts…",
];

function showLoading() {
  loadingOverlay.classList.add("show");
  let i = 0;
  const iv = setInterval(() => {
    if (loadingStep) loadingStep.textContent = STEPS[i % STEPS.length];
    i++;
    if (!loadingOverlay.classList.contains("show")) clearInterval(iv);
  }, 900);
}

function hideLoading() {
  loadingOverlay.classList.remove("show");
}

// ── Render Plotly from JSON ───────────────────────────────────────────────────
function renderChart(elId, chartJson) {
  const el = $(elId);
  if (!el) return;
  try {
    const fig = typeof chartJson === "string" ? JSON.parse(chartJson) : chartJson;
    // Merge our layout on top
    fig.layout = Object.assign({}, APP.chartLayout, fig.layout || {});
    Plotly.react(el, fig.data || [], fig.layout, plotlyConfig);
  } catch (e) {
    console.error("Chart render error:", e);
  }
}

// ── Render placeholder ────────────────────────────────────────────────────────
function showPlaceholder(elId, icon = "🌧️", text = "Run a prediction to see data") {
  const el = $(elId);
  if (!el) return;
  el.innerHTML = `<div class="placeholder-state">
    <div class="placeholder-icon">${icon}</div>
    <div class="placeholder-text">${text}</div>
  </div>`;
}

// ── Update KPI cards ──────────────────────────────────────────────────────────
function updateKPIs(data) {
  const rf  = data.rf_metrics  || {};
  const lst = data.lstm_metrics || {};
  const best = data.best_model;
  const risk = data.flood_risk || {};

  // Best model
  setEl("kpiBestModel", best);
  const bmEl = $("kpiBestModel");
  if (bmEl) bmEl.className = "kpi-value cyan";

  // RMSE
  const rmse = best === "LSTM" ? (lst.rmse ?? rf.rmse) : rf.rmse;
  setEl("kpiRMSE", rmse !== undefined ? rmse.toFixed(2) : "—");

  // MAE
  const mae = best === "LSTM" ? (lst.mae ?? rf.mae) : rf.mae;
  setEl("kpiMAE", mae !== undefined ? mae.toFixed(2) : "—");

  // R2
  const r2 = best === "LSTM" ? (lst.r2 ?? rf.r2) : rf.r2;
  setEl("kpiR2", r2 !== undefined ? r2.toFixed(4) : "—");

  // Predicted rainfall
  setEl("kpiPredRain", data.latest_pred ? `${data.latest_pred} mm` : "—");

  // Flood risk
  const riskEl = $("kpiFloodRisk");
  if (riskEl) {
    const cls = { low: "green", moderate: "yellow", high: "red", severe: "red" };
    riskEl.className = "kpi-value " + (cls[risk.level] || "");
    riskEl.textContent = risk.label || "—";
  }

  // Risk meter bars
  const bars = document.querySelectorAll(".risk-bar");
  bars.forEach(b => b.className = "risk-bar");
  const rmap = { low: 1, moderate: 2, high: 3, severe: 3 };
  const n = rmap[risk.level] || 0;
  bars.forEach((b, i) => {
    if (i < n) b.classList.add(`active-${risk.level}`);
  });

  // Confidence (approx from R²)
  const conf = r2 !== undefined ? Math.max(0, Math.min(100, Math.round(r2 * 100))) : "—";
  setEl("kpiConfidence", conf !== "—" ? `${conf}%` : "—");

  // Header district/state
  setEl("headerDistrict", `${data.district} District Forecast`);
}

function setEl(id, val) {
  const el = $(id);
  if (el) el.textContent = val;
}

// ── Model comparison table ────────────────────────────────────────────────────
function updateCompareTable(data) {
  const tbody = $("compareTableBody");
  if (!tbody) return;
  const rf  = data.rf_metrics  || {};
  const lst = data.lstm_metrics || {};
  const best = data.best_model;

  const rows = [
    { name: "LSTM",          m: lst, isBest: best === "LSTM" },
    { name: "Random Forest", m: rf,  isBest: best === "Random Forest" },
  ];

  tbody.innerHTML = rows.map(r => `
    <tr>
      <td>
        <strong style="color:var(--text-primary)">${r.name}</strong>
        ${r.isBest ? '<span class="winner-badge ms-2">★ Best</span>' : ""}
      </td>
      <td>${r.m.rmse !== undefined ? r.m.rmse.toFixed(3) : "—"}</td>
      <td>${r.m.mae  !== undefined ? r.m.mae.toFixed(3)  : "—"}</td>
      <td style="color:${r.m.r2 >= 0 ? "var(--green)" : "var(--red)"}">
        ${r.m.r2 !== undefined ? r.m.r2.toFixed(4) : "—"}
      </td>
      <td>
        <span style="color:${r.isBest ? 'var(--cyan)' : 'var(--text-muted)'}">
          ${r.isBest ? "✓ Selected" : "—"}
        </span>
      </td>
    </tr>`).join("");
}

// ── MAIN: Run Prediction ──────────────────────────────────────────────────────
async function runPrediction() {
  const state    = stateSelect?.value;
  const district = districtSelect?.value;

  if (!state || !district) {
    toast("Please select both State and District", "error");
    return;
  }

  APP.currentState    = state;
  APP.currentDistrict = district;

  showLoading();

  try {
    const res  = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state, district }),
    });
    const data = await res.json();

    if (data.error) { toast(data.error, "error"); hideLoading(); return; }

    APP.bestModel = data.best_model;
    setEl("forecastModelLabel", data.best_model);

    updateKPIs(data);
    updateCompareTable(data);

    const charts = data.charts || {};
    renderChart("chartValidation", charts.validation);
    renderChart("chartComparison", charts.comparison);
    renderChart("chartScatter",    charts.scatter);
    renderChart("chartMonthly",    charts.monthly);

    // Show results section
    const res_sec = $("resultsSection");
    if (res_sec) res_sec.style.display = "block";

    $("dashboardPlaceholder")?.style && ($("dashboardPlaceholder").style.display = "none");

    toast(`✓ Prediction complete · Best model: ${data.best_model}`, "success");

  } catch (e) {
    toast("Network error: " + e.message, "error");
    console.error(e);
  } finally {
    hideLoading();
  }
}

// ── Run Forecast ──────────────────────────────────────────────────────────────
async function runForecast() {
  if (!APP.currentState || !APP.currentDistrict) {
    toast("Run a prediction first, then forecast", "error");
    return;
  }

  showLoading();
  if (loadingStep) loadingStep.textContent = `Forecasting to ${APP.forecastYear}…`;

  try {
    const res  = await fetch("/api/forecast", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        state:       APP.currentState,
        district:    APP.currentDistrict,
        target_year: APP.forecastYear,
        best_model:  APP.bestModel,
      }),
    });
    const data = await res.json();
    if (data.error) { toast(data.error, "error"); return; }

    renderChart("chartForecast", data.chart);
    $("forecastSection")?.style && ($("forecastSection").style.display = "block");

    // Update forecast flood risk card
    const fr = data.flood_risk || {};
    setEl("forecastRiskLabel", fr.label || "—");
    setEl("forecastPredYear", `${APP.forecastYear} forecast`);
    setEl("forecastPredVal", data.predictions?.slice(-1)[0] + " mm" || "—");

    toast(`✓ Forecast to ${data.target_year} complete`, "success");

  } catch (e) {
    toast("Forecast error: " + e.message, "error");
  } finally {
    hideLoading();
  }
}

// ── Reset ─────────────────────────────────────────────────────────────────────
function resetDashboard() {
  APP.currentState = null;
  APP.currentDistrict = null;
  APP.bestModel = "LSTM";

  const res_sec = $("resultsSection");
  if (res_sec) res_sec.style.display = "none";
  const fc_sec = $("forecastSection");
  if (fc_sec) fc_sec.style.display = "none";
  const ph = $("dashboardPlaceholder");
  if (ph) ph.style.display = "flex";

  stateSelect.value = "";
  districtSelect.innerHTML = '<option value="">Select District</option>';
  setEl("headerDistrict", "Select a Location");

  // Reset KPIs
  ["kpiBestModel","kpiRMSE","kpiMAE","kpiR2","kpiPredRain","kpiFloodRisk","kpiConfidence"]
    .forEach(id => setEl(id, "—"));

  toast("Dashboard reset", "info");
}

// ── Retrain (force) ───────────────────────────────────────────────────────────
async function retrainModels() {
  if (!APP.currentState || !APP.currentDistrict) {
    toast("Select state & district first", "error");
    return;
  }
  toast("Retraining models (cache cleared)…", "info");
  // Force retrain by calling with a special flag (handled server-side via clearing cache)
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      state:    APP.currentState,
      district: APP.currentDistrict,
      force:    true,
    }),
  });
  await runPrediction();
}

// ── Heatmap ───────────────────────────────────────────────────────────────────
async function loadHeatmap(state) {
  if (!state) return;
  const res  = await fetch("/api/heatmap", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ state }),
  });
  const data = await res.json();
  if (data.chart) renderChart("chartHeatmap", data.chart);
}

// Expose globals for onclick
window.runPrediction  = runPrediction;
window.runForecast    = runForecast;
window.resetDashboard = resetDashboard;
window.retrainModels  = retrainModels;

// Trigger heatmap on state change
if (stateSelect) {
  stateSelect.addEventListener("change", () => loadHeatmap(stateSelect.value));
}

// Init placeholders
document.addEventListener("DOMContentLoaded", () => {
  ["chartValidation","chartComparison","chartScatter","chartMonthly","chartForecast","chartHeatmap"]
    .forEach(id => showPlaceholder(id));
});
