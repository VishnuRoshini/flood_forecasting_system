/* ═══════════════════════════════════════════════════════════
   FloodSense — main.js
   Complete frontend logic: AJAX, charts, UI, justification
═══════════════════════════════════════════════════════════ */
"use strict";

// ── App State ──────────────────────────────────────────────────────────────────
const APP = {
  currentState:    null,
  currentDistrict: null,
  bestModel:       null,
  forecastYear:    2030,
  lastPrediction:  null,   // full API response cached here
};

const plotlyConfig = {
  responsive: true,
  displayModeBar: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["sendDataToCloud", "lasso2d", "select2d"],
};

// Chart layout overrides (dark theme)
const CHART_LAYOUT_OVERRIDE = {
  paper_bgcolor: "#111827",
  plot_bgcolor:  "#0a0e17",
  font: { color: "#e6edf3", family: "Inter, sans-serif", size: 12 },
  margin: { l: 55, r: 25, t: 50, b: 50 },
  xaxis: { gridcolor: "#1f2d3d", linecolor: "#1f2d3d", zerolinecolor: "#1f2d3d" },
  yaxis: { gridcolor: "#1f2d3d", linecolor: "#1f2d3d", zerolinecolor: "#1f2d3d" },
  legend: { bgcolor: "rgba(0,0,0,0.5)", bordercolor: "#1f2d3d", borderwidth: 1, font: { size: 12 } },
  hovermode: "x unified",
};

// ── DOM Helpers ────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const stateSelect    = $("stateSelect");
const districtSelect = $("districtSelect");
const forecastSlider = $("forecastSlider");
const forecastVal    = $("forecastVal");
const loadingOverlay = $("loadingOverlay");
const loadingStep    = $("loadingStep");
const loadingTitle   = $("loadingTitle");

function setEl(id, val, cls = null) {
  const el = $(id);
  if (!el) return;
  el.textContent = val;
  if (cls !== null) el.className = cls;
}

function setHtml(id, html) {
  const el = $(id);
  if (el) el.innerHTML = html;
}

// ── Clock ──────────────────────────────────────────────────────────────────────
function updateClock() {
  const el = $("liveClock");
  if (el) el.textContent = new Date().toLocaleTimeString("en-IN");
}
setInterval(updateClock, 1000);
updateClock();

// ── Forecast Slider ────────────────────────────────────────────────────────────
if (forecastSlider) {
  forecastSlider.addEventListener("input", () => {
    APP.forecastYear = parseInt(forecastSlider.value);
    if (forecastVal) forecastVal.textContent = APP.forecastYear;
  });
}

// ── State → District Cascade ───────────────────────────────────────────────────
if (stateSelect) {
  stateSelect.addEventListener("change", async () => {
    const state = stateSelect.value;
    districtSelect.innerHTML = '<option value="">Loading…</option>';
    districtSelect.disabled = true;

    if (!state) {
      districtSelect.innerHTML = '<option value="">— Select District —</option>';
      return;
    }

    try {
      const res  = await fetch(`/api/districts?state=${encodeURIComponent(state)}`);
      const data = await res.json();
      districtSelect.innerHTML = '<option value="">— Select District —</option>';
      (data.districts || []).forEach(d => {
        const opt = document.createElement("option");
        opt.value = d;
        opt.textContent = d.split(" ").map(w => w.charAt(0) + w.slice(1).toLowerCase()).join(" ");
        districtSelect.appendChild(opt);
      });
      districtSelect.disabled = false;
    } catch {
      districtSelect.innerHTML = '<option value="">Error loading districts</option>';
    }

    // Auto-load heatmap when state changes
    loadHeatmap(state);
  });
}

// ── Toast ──────────────────────────────────────────────────────────────────────
function toast(msg, type = "info") {
  const c = $("toastContainer");
  if (!c) return;
  const icons = { success: "✅", error: "❌", info: "ℹ️" };
  const el = document.createElement("div");
  el.className = `toast-msg ${type}`;
  el.innerHTML = `<span>${icons[type] || "ℹ️"}</span><span>${msg}</span>`;
  c.appendChild(el);
  setTimeout(() => { el.style.opacity = "0"; setTimeout(() => el.remove(), 300); }, 4000);
}

// ── Loading ────────────────────────────────────────────────────────────────────
const STEPS = [
  "Initialising pipeline…",
  "Loading 1901–2010 training data…",
  "Feature engineering (lag, rolling mean)…",
  "Training Random Forest (200 trees)…",
  "Training LSTM neural network…",
  "Validating on 2011–2015 ground truth…",
  "Comparing model accuracy (RMSE, R²)…",
  "Selecting best model…",
  "Generating interactive charts…",
];

function showLoading(title = "Training AI Models…") {
  if (loadingTitle) loadingTitle.textContent = title;
  loadingOverlay.classList.add("show");
  setStatus("loading", "Processing…");
  let i = 0;
  const iv = setInterval(() => {
    if (loadingStep) loadingStep.textContent = STEPS[i % STEPS.length];
    i++;
    if (!loadingOverlay.classList.contains("show")) clearInterval(iv);
  }, 950);
}

function hideLoading() {
  loadingOverlay.classList.remove("show");
  setStatus("ready", "Ready");
}

function setStatus(state, text) {
  const badge = $("statusBadge");
  const dot   = badge?.querySelector(".status-dot");
  const span  = $("statusText");
  if (span) span.textContent = text;
  if (badge) {
    badge.className = "status-badge" + (state === "loading" ? " loading" : "");
  }
}

// ── Render Plotly ──────────────────────────────────────────────────────────────
function renderChart(elId, chartJson) {
  const el = $(elId);
  if (!el || !chartJson) return;
  try {
    const fig = typeof chartJson === "string" ? JSON.parse(chartJson) : chartJson;
    fig.layout = Object.assign({}, CHART_LAYOUT_OVERRIDE, fig.layout || {});
    Plotly.react(el, fig.data || [], fig.layout, plotlyConfig);
  } catch (e) {
    console.error("Chart render error:", elId, e);
  }
}

// ── Risk styling ───────────────────────────────────────────────────────────────
function applyRiskStyle(elId, level, label) {
  const el = $(elId);
  if (!el) return;
  const cls = { low: "green", moderate: "yellow", high: "orange", severe: "red" };
  el.className = "kpi-value " + (cls[level] || "");
  el.textContent = label || "—";
}

// ── Update KPI Cards ───────────────────────────────────────────────────────────
function updateKPIs(data) {
  const rf   = data.rf_metrics   || {};
  const lstm = data.lstm_metrics || {};
  const best = data.best_model;
  const risk = data.flood_risk   || {};

  const bm = best === "LSTM" ? lstm : rf;

  setEl("kpiBestModel", best || "—", "kpi-value cyan");
  setEl("kpiRMSE",    bm.rmse !== undefined ? bm.rmse.toFixed(2) : "—");
  setEl("kpiMAE",     bm.mae  !== undefined ? bm.mae.toFixed(2)  : "—");
  setEl("kpiR2",      bm.r2   !== undefined ? bm.r2.toFixed(4)   : "—");
  const accuracy = data.best_model_accuracy !== undefined && data.best_model_accuracy !== null
    ? data.best_model_accuracy
    : (bm.r2 !== undefined ? Math.max(0, Math.min(100, bm.r2 * 100)) : null);
  setEl("kpiAccuracy", accuracy !== null ? `${accuracy.toFixed(1)}%` : "—", "kpi-value cyan");
  setEl("kpiPredRain", data.latest_pred ? `${data.latest_pred} mm` : "—", "kpi-value cyan");
  setEl("kpiHistMean", data.hist_mean   ? `${data.hist_mean} mm`   : "—");

  // Flood risk
  applyRiskStyle("kpiFloodRisk", risk.level, risk.label);

  // Risk meter bars (4 bars now: low / moderate / high / severe)
  const bars = document.querySelectorAll(".risk-bar");
  bars.forEach(b => { b.className = "risk-bar"; });
  const rmap = { low: 1, moderate: 2, high: 3, severe: 4 };
  const n = rmap[risk.level] || 0;
  bars.forEach((b, i) => { if (i < n) b.classList.add(`active-${risk.level}`); });

  // Confidence %
  const conf = bm.r2 !== undefined
    ? Math.max(0, Math.min(100, Math.round(bm.r2 * 100)))
    : "—";
  setEl("kpiConfidence", conf !== "—" ? `${conf}%` : "—", "kpi-value cyan");

  // Header
  setEl("headerDistrict", `${data.district.split(" ").map(w => w.charAt(0)+w.slice(1).toLowerCase()).join(" ")} District Forecast`);
}

// ── Justification Banner ───────────────────────────────────────────────────────
function updateJustification(data) {
  const text = data.justification || "";
  const best = data.best_model || "model";

  // Dashboard banner
  const b1 = $("justificationBanner");
  if (b1 && text) {
    b1.style.display = "block";
    setEl("justModelName", best);
    setEl("justText", text);
  }

  // Comparison tab banner (duplicate)
  const b2 = $("justificationBanner2");
  if (b2 && text) {
    b2.style.display = "block";
    setEl("justModelName2", best);
    setEl("justText2", text);
  }
}

// ── Model Comparison Table ─────────────────────────────────────────────────────
function updateCompareTable(data) {
  const tbody = $("compareTableBody");
  if (!tbody) return;
  const rf   = data.rf_metrics   || {};
  const lstm = data.lstm_metrics || {};
  const best = data.best_model;

  const rmseQuality = rmse => {
    if (rmse < 100)  return '<span style="color:var(--green)">Excellent</span>';
    if (rmse < 250)  return '<span style="color:var(--yellow)">Good</span>';
    if (rmse < 500)  return '<span style="color:var(--orange)">Fair</span>';
    return '<span style="color:var(--red)">Poor</span>';
  };

  const rows = [];

  if (Object.keys(lstm).length) {
    rows.push({ name: "LSTM (Neural Net)", m: lstm, isBest: best === "LSTM" });
  }
  rows.push({ name: "Random Forest", m: rf, isBest: best === "Random Forest" });

  tbody.innerHTML = rows.map(r => `
    <tr>
      <td>
        <strong>${r.name}</strong>
        ${r.isBest ? '<span class="winner-badge">★ Best</span>' : ""}
      </td>
      <td style="color:${r.m.rmse < 250 ? 'var(--green)' : 'var(--yellow)'}">
        ${r.m.rmse !== undefined ? r.m.rmse.toFixed(2) : "—"}
      </td>
      <td>${r.m.mae !== undefined ? r.m.mae.toFixed(2) : "—"}</td>
      <td style="color:${r.m.r2 >= 0.5 ? 'var(--green)' : r.m.r2 >= 0 ? 'var(--yellow)' : 'var(--red)'}">
        ${r.m.r2 !== undefined ? r.m.r2.toFixed(4) : "—"}
      </td>
      <td>${r.m.rmse !== undefined ? rmseQuality(r.m.rmse) : "—"}</td>
      <td>
        ${r.isBest
          ? '<span style="color:var(--cyan);font-weight:700">✓ Selected</span>'
          : '<span style="color:var(--text-muted)">—</span>'
        }
      </td>
    </tr>`).join("");
}

// ── MAIN: Run Prediction ───────────────────────────────────────────────────────
async function runPrediction(force = false) {
  const state    = stateSelect?.value;
  const district = districtSelect?.value;

  if (!state || !district) {
    toast("Please select both a State and a District first", "error");
    return;
  }

  APP.currentState    = state;
  APP.currentDistrict = district;

  showLoading("Training AI Models…");

  try {
    const res  = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state, district, force }),
    });
    const data = await res.json();

    if (data.error) { toast("Error: " + data.error, "error"); hideLoading(); return; }

    // Cache
    APP.lastPrediction = data;
    APP.bestModel      = data.best_model;

    // Update UI
    updateKPIs(data);
    updateJustification(data);
    updateCompareTable(data);

    // Render charts
    const charts = data.charts || {};
    renderChart("chartValidation", charts.validation);
    renderChart("chartComparison", charts.comparison);
    renderChart("chartScatter",    charts.scatter);
    renderChart("chartMonthly",    charts.monthly);

    // Feature importance chart
    if (charts.feature_importance) {
      renderChart("chartFeatureImportance", charts.feature_importance);
      if ($("featureImportanceSection")) $("featureImportanceSection").style.display = "flex";
      if ($("featureImportanceCard"))    $("featureImportanceCard").style.display    = "block";
    }

    // Show sections
    const res_sec = $("resultsSection");
    if (res_sec) res_sec.style.display = "block";
    const mainTabs = $("mainTabs");
    if (mainTabs) mainTabs.style.display = "flex";
    const ph = $("dashboardPlaceholder");
    if (ph) ph.style.display = "none";

    // Enable forecast button
    const btnFc = $("btnForecast");
    if (btnFc) btnFc.disabled = false;
    setEl("forecastModelLabel", data.best_model);

    // Auto-load heatmap for the state
    loadHeatmap(state);

    const isCached = force ? false : true;
    toast(`Prediction complete · Best model: ${data.best_model}`, "success");

  } catch (e) {
    toast("Network error: " + e.message, "error");
    console.error(e);
  } finally {
    hideLoading();
  }
}

// ── Run Forecast ───────────────────────────────────────────────────────────────
async function runForecast() {
  if (!APP.currentState || !APP.currentDistrict) {
    toast("Run a prediction first before forecasting", "error");
    return;
  }

  showLoading(`Forecasting to ${APP.forecastYear}…`);
  if (loadingStep) loadingStep.textContent = `Using ${APP.bestModel || "best model"} to project ${APP.forecastYear}…`;

  try {
    const res  = await fetch("/api/forecast", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        state:       APP.currentState,
        district:    APP.currentDistrict,
        target_year: APP.forecastYear,
        best_model:  APP.bestModel || "Random Forest",
      }),
    });
    const data = await res.json();
    if (data.error) { toast("Forecast error: " + data.error, "error"); return; }

    renderChart("chartForecast", data.chart);

    const fc_sec = $("forecastSection");
    if (fc_sec) {
      fc_sec.style.display = "block";
      fc_sec.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    // Update forecast KPIs
    const fr = data.flood_risk || {};
    const finalPred = data.predictions?.slice(-1)[0];

    setEl("forecastPredYear", `${APP.forecastYear}`);
    setEl("forecastPredVal", finalPred !== undefined ? `${finalPred.toFixed(1)} mm` : "—");

    applyRiskStyle("forecastRiskLabel", fr.level, fr.label);
    setEl("forecastRiskDesc", fr.description || "");

    toast(`Forecast to ${data.target_year} complete`, "success");

  } catch (e) {
    toast("Forecast error: " + e.message, "error");
  } finally {
    hideLoading();
  }
}

// ── Reset ──────────────────────────────────────────────────────────────────────
function resetDashboard() {
  APP.currentState    = null;
  APP.currentDistrict = null;
  APP.bestModel       = null;
  APP.lastPrediction  = null;

  // Hide sections
  const ids = ["resultsSection", "forecastSection", "justificationBanner",
               "justificationBanner2", "featureImportanceSection", "featureImportanceCard"];
  ids.forEach(id => { const el = $(id); if (el) el.style.display = "none"; });

  const mainTabs = $("mainTabs");
  if (mainTabs) mainTabs.style.display = "none";

  const ph = $("dashboardPlaceholder");
  if (ph) ph.style.display = "flex";

  switchTab("dashboard");

  // Reset selects
  if (stateSelect)    stateSelect.value = "";
  if (districtSelect) {
    districtSelect.innerHTML = '<option value="">— Select District —</option>';
    districtSelect.disabled = true;
  }

  // Reset KPIs
  const kpiIds = ["kpiBestModel","kpiRMSE","kpiMAE","kpiR2","kpiAccuracy","kpiPredRain",
                  "kpiFloodRisk","kpiConfidence","kpiHistMean"];
  kpiIds.forEach(id => setEl(id, "—"));

  // Reset risk bars
  document.querySelectorAll(".risk-bar").forEach(b => b.className = "risk-bar");

  // Disable forecast button
  const btnFc = $("btnForecast");
  if (btnFc) btnFc.disabled = true;

  setEl("headerDistrict", "Select a Location to Begin");
  toast("Dashboard reset", "info");
}

// ── Retrain ────────────────────────────────────────────────────────────────────
async function retrainModels() {
  if (!APP.currentState || !APP.currentDistrict) {
    toast("Select State & District first, then click Retrain", "error");
    return;
  }
  toast("Cache cleared — retraining both models from scratch…", "info");
  await runPrediction(true);
}

// ── Heatmap ────────────────────────────────────────────────────────────────────
async function loadHeatmap(state) {
  if (!state) return;
  try {
    const res  = await fetch("/api/heatmap", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state }),
    });
    const data = await res.json();
    if (data.chart) renderChart("chartHeatmap", data.chart);
  } catch (e) {
    console.warn("Heatmap load failed:", e);
  }
}

// ── Tabs ───────────────────────────────────────────────────────────────────────
function switchTab(tabId) {
  const isDash = tabId === "dashboard";

  const tDash = $("tabDashboard");
  const tComp = $("tabComparison");
  if (tDash) tDash.className = "btn-tab" + (isDash ? " active" : "");
  if (tComp) tComp.className = "btn-tab" + (!isDash ? " active" : "");

  const cDash = $("dashboardTabContent");
  const cComp = $("comparisonTabContent");
  if (cDash) cDash.style.display = isDash ? "block" : "none";
  if (cComp) cComp.style.display = !isDash ? "block" : "none";

  // If switching to comparison with existing data, re-render comparison chart
  if (!isDash && APP.lastPrediction) {
    setTimeout(() => {
      renderChart("chartComparison", APP.lastPrediction.charts?.comparison);
    }, 50);
  }
}

// ── Globals ────────────────────────────────────────────────────────────────────
window.runPrediction  = runPrediction;
window.runForecast    = runForecast;
window.resetDashboard = resetDashboard;
window.retrainModels  = retrainModels;
window.switchTab      = switchTab;

// ── Init ───────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  // Ensure district is disabled on load
  if (districtSelect) districtSelect.disabled = true;
});
