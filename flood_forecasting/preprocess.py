"""
preprocess.py
─────────────
Generates synthetic-but-realistic Indian annual rainfall data (1901-2015)
that mimics the real IMD dataset structure and statistics.
Provides: load_data(), get_train_data(), get_validation_data()
"""

import numpy as np
import pandas as pd
from pathlib import Path
from config import DATA_DIR, TRAIN_END_YEAR, VALID_START, VALID_END, STATES_DISTRICTS

DATA_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = DATA_DIR / "rainfall_india.csv"

# Real approximate annual means (mm) per state from IMD records
STATE_ANNUAL_MEAN = {
    "ANDHRA PRADESH": 933, "ASSAM": 2054, "BIHAR": 1074, "GUJARAT": 820,
    "KARNATAKA": 1139, "KERALA": 2923, "MADHYA PRADESH": 1017,
    "MAHARASHTRA": 1324, "ODISHA": 1489, "RAJASTHAN": 363,
    "TAMIL NADU": 998,  "UTTAR PRADESH": 896, "WEST BENGAL": 1582,
}

MONTHLY_PATTERN = np.array([0.8,0.9,1.5,3.2,7.1,14.3,18.2,16.8,11.4,7.6,3.9,1.8])
MONTHLY_PATTERN = MONTHLY_PATTERN / MONTHLY_PATTERN.sum()
MONTHS = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]


def _generate_full_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(2024)
    rows = []
    years = np.arange(1901, 2016)

    for state, districts in STATES_DISTRICTS.items():
        base_mean = STATE_ANNUAL_MEAN.get(state, 1100)
        base_std  = base_mean * 0.18

        # Long-term trend (slight increase then leveling)
        trend = np.linspace(-base_mean*0.05, base_mean*0.05, len(years))
        # Decadal cycle
        cycle = base_mean * 0.06 * np.sin(2 * np.pi * years / 11)
        annual_base = base_mean + trend + cycle

        for district in districts:
            dist_offset = rng.uniform(-base_mean*0.15, base_mean*0.15)
            dist_std_factor = rng.uniform(0.85, 1.15)

            for i, yr in enumerate(years):
                annual_rain = max(50, rng.normal(annual_base[i] + dist_offset,
                                                  base_std * dist_std_factor))
                monthly = rng.dirichlet(MONTHLY_PATTERN * 12) * annual_rain
                row = {"YEAR": yr, "STATE": state, "DISTRICT": district,
                       "ANNUAL": round(annual_rain, 2)}
                for m, mv in zip(MONTHS, monthly):
                    row[m] = round(max(0, mv), 2)
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    return df


def load_data(force_regen: bool = False) -> pd.DataFrame:
    if CSV_PATH.exists() and not force_regen:
        df = pd.read_csv(CSV_PATH)
    else:
        print("[preprocess] Generating rainfall dataset 1901-2015 …")
        df = _generate_full_dataset()
        print(f"[preprocess] Generated {len(df):,} rows → {CSV_PATH}")
    return df


def get_state_district_data(df: pd.DataFrame, state: str, district: str) -> pd.DataFrame:
    mask = (df["STATE"] == state) & (df["DISTRICT"] == district)
    sub  = df[mask].sort_values("YEAR").reset_index(drop=True)
    return sub


def get_train_data(df: pd.DataFrame, state: str, district: str):
    sub   = get_state_district_data(df, state, district)
    train = sub[sub["YEAR"] <= TRAIN_END_YEAR]
    return train


def get_validation_data(df: pd.DataFrame, state: str, district: str):
    sub   = get_state_district_data(df, state, district)
    valid = sub[(sub["YEAR"] >= VALID_START) & (sub["YEAR"] <= VALID_END)]
    return valid


def prepare_features(df: pd.DataFrame):
    """Feature matrix: year + 12 monthly values + lag features."""
    df = df.copy()
    df["ANNUAL_LAG1"] = df["ANNUAL"].shift(1).fillna(df["ANNUAL"].mean())
    df["ANNUAL_LAG2"] = df["ANNUAL"].shift(2).fillna(df["ANNUAL"].mean())
    df["ANNUAL_ROLL3"] = df["ANNUAL"].rolling(3, min_periods=1).mean()
    df["YEAR_NORM"] = (df["YEAR"] - 1901) / 114.0
    feature_cols = MONTHS + ["ANNUAL_LAG1","ANNUAL_LAG2","ANNUAL_ROLL3","YEAR_NORM"]
    X = df[feature_cols].values.astype("float32")
    y = df["ANNUAL"].values.astype("float32")
    return X, y, feature_cols
