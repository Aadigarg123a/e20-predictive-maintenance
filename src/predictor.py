"""
predictor.py
Run inference on new sensor data using the trained model.
"""

import argparse
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models/saved/rf_model.pkl")
SCALER_PATH = Path("models/saved/scaler.pkl")

FEATURE_COLS = [
    "temperature_C", "vibration_mm_s", "pressure_bar", "rpm", "oil_level_pct",
    "temperature_C_rolling_mean", "temperature_C_rolling_std",
    "vibration_mm_s_rolling_mean", "vibration_mm_s_rolling_std",
    "pressure_bar_rolling_mean", "pressure_bar_rolling_std",
    "rpm_rolling_mean", "rpm_rolling_std",
]


def predict(input_path: str):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    df = pd.read_csv(input_path)
    X = df[FEATURE_COLS]
    X_sc = scaler.transform(X)

    preds = model.predict(X_sc)
    probs = model.predict_proba(X_sc)[:, 1]

    df["predicted_failure"] = preds
    df["failure_probability"] = probs.round(4)

    alerts = df[df["predicted_failure"] == 1]
    print(f"⚠️  {len(alerts)} failure events predicted out of {len(df)} readings.")

    out = input_path.replace(".csv", "_predictions.csv")
    df.to_csv(out, index=False)
    print(f"✅ Predictions saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    args = parser.parse_args()
    predict(args.input)
