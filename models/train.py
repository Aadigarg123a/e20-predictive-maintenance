"""
train.py
Train a Random Forest classifier for engine failure prediction.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/sensor_features.csv")
MODEL_DIR = Path("models/saved")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "temperature_C", "vibration_mm_s", "pressure_bar", "rpm", "oil_level_pct",
    "temperature_C_rolling_mean", "temperature_C_rolling_std",
    "vibration_mm_s_rolling_mean", "vibration_mm_s_rolling_std",
    "pressure_bar_rolling_mean", "pressure_bar_rolling_std",
    "rpm_rolling_mean", "rpm_rolling_std",
]
TARGET_COL = "failure"


def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y


def train():
    print("📂 Loading data...")
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    print("🤖 Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Failure"]))

    joblib.dump(model, MODEL_DIR / "rf_model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    print(f"\n✅ Model saved to {MODEL_DIR}/rf_model.pkl")


if __name__ == "__main__":
    train()
