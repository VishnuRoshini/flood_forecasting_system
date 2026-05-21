# 🌊 FloodSense — AI-Based Flood Forecasting System

**AI-Based Flood Forecasting and Rainfall Prediction for Disaster-Prone Indian Regions**  
Using LSTM Neural Networks and Random Forest — Trained on 1901–2010 IMD Rainfall Data

---

## 📸 Features

| Feature | Details |
|---|---|
| **Training Data** | 1901–2010 Indian district-wise rainfall |
| **Validation** | Predicts 2011–2015, compared to actual values |
| **Models** | LSTM (TensorFlow) + Random Forest (scikit-learn) |
| **Auto-selection** | Best model chosen by lowest RMSE |
| **Forecast** | Slider 2025–2035 with confidence interval |
| **Charts** | Plotly interactive: Validation, Comparison, Scatter, Monthly, Heatmap |
| **States** | 13 Indian states, 200+ districts |

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone <repo-url>
cd flood_forecasting
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run

```bash
python app.py
```

Open → **http://127.0.0.1:5000**

---

## 🖥️ How to Use

1. **Select State** from the left sidebar dropdown
2. **Select District** (auto-loads based on state)
3. Set **Forecast Year** using the slider (2025–2035)
4. Click **⚡ Run Prediction**
   - Data generates automatically
   - LSTM trains on 1901–2010
   - RF trains on 1901–2010
   - Both validate against 2011–2015 actuals
   - Best model auto-selected
5. View **Validation Chart** — 3 lines: Actual (blue), RF (orange), LSTM (red)
6. Click **📈 Run Forecast** for future prediction

---

## 📊 ML Pipeline

```
Raw Data (1901-2015)
       ↓
Feature Engineering (monthly + lag features)
       ↓
Train Split: 1901–2010 (train both models)
       ↓
┌─────────────┐    ┌──────────────────┐
│ LSTM Model  │    │  Random Forest   │
│ TensorFlow  │    │  scikit-learn    │
└─────┬───────┘    └────────┬─────────┘
      │                     │
      └──────── Validate 2011–2015 ──────┘
                      ↓
           Compare: RMSE, MAE, R²
                      ↓
            Auto-Select Best Model
                      ↓
            Future Forecast (2025–2035)
```

---

## 🌐 Deploy on Render

1. Push to GitHub
2. New Web Service on render.com
3. Build: `pip install -r requirements.txt`
4. Start: `gunicorn app:app`
5. Set env: `SECRET_KEY=your-key`

---

## 📁 Project Structure

```
flood_forecasting/
├── app.py               # Flask routes
├── config.py            # All constants
├── preprocess.py        # Data generation & features
├── lstm_model.py        # LSTM train/predict/eval
├── random_forest_model.py  # RF train/predict/eval
├── evaluation.py        # Compare & select best
├── forecast.py          # Future forecasting
├── visualization.py     # All Plotly charts
├── train.py             # Orchestration (cached)
├── static/css/main.css  # Dark futuristic UI
├── static/js/main.js    # AJAX + chart rendering
└── templates/index.html # Single-page dashboard
```

---

## 🔬 Validation Methodology

The key scientific proof of model quality:

- **Train**: Both models learn on 110 years (1901–2010)  
- **Validate**: Predict 2011, 2012, 2013, 2014, 2015  
- **Compare**: Predicted values vs actual IMD records  
- **Result**: Chart shows how close each model's line tracks the actual blue line

LSTM typically wins on time-series data due to sequence learning.

---

*Built with Flask · TensorFlow · scikit-learn · Plotly*
