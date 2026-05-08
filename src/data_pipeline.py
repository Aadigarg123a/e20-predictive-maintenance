"""
data_pipeline.py
Sensor data ingestion and preprocessing for E20 Engine Predictive Maintenance.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def simulate_sensor_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic engine sensor data for demo/testing purposes."""
    np.random.seed(seed)
    t = np.linspace(0, 500, n_samples)

    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n_samples, freq="1min"),
        "temperature_C": 80 + 10 * np.sin(t / 50) + np.random.normal(0, 2, n_samples),
        "vibration_mm_s": 1.5 + 0.5 * np.sin(t / 30) + np.random.normal(0, 0.1, n_samples),
        "pressure_bar": 5.0 + np.random.normal(0, 0.3, n_samples),
        "rpm": 3000 + 200 * np.sin(t / 20) + np.random.normal(0, 50, n_samples),
        "oil_level_pct": np.clip(100 - t / 50 + np.random.normal(0, 1, n_samples), 0, 100),
    })

    # Inject synthetic failure events
    failure_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    df["failure"] = 0
    df.loc[failure_idx, "failure"] = 1
    df.loc[failure_idx, "temperature_C"] += np.random.uniform(20, 50, len(failure_idx))
    df.loc[failure_idx, "vibration_mm_s"] += np.random.uniform(2, 5, len(failure_idx))

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove outliers and fill missing values."""
    df = df.dropna()
    for col in ["temperature_C", "vibration_mm_s", "pressure_bar", "rpm"]:
        q_low, q_high = df[col].quantile(0.01), df[col].quantile(0.99)
        df = df[(df[col] >= q_low) & (df[col] <= q_high)]
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Add rolling statistics as time-series features."""
    for col in ["temperature_C", "vibration_mm_s", "pressure_bar", "rpm"]:
        df[f"{col}_rolling_mean"] = df[col].rolling(window, min_periods=1).mean()
        df[f"{col}_rolling_std"] = df[col].rolling(window, min_periods=1).std().fillna(0)
    return df


def run_pipeline():
    print("📡 Simulating sensor data...")
    df = simulate_sensor_data()

    print("🧹 Cleaning data...")
    df = clean_data(df)

    print("⚙️  Engineering features...")
    df = add_features(df)

    out_path = PROCESSED_DIR / "sensor_features.csv"
    df.to_csv(out_path, index=False)
    print(f"✅ Pipeline complete. Saved to {out_path} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    run_pipeline()
