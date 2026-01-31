from math import sqrt

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR


def evaluate_model():
    features_path = PROCESSED_DATA_DIR / "features_sanmarcos.csv"
    model_path = MODELS_DIR / "rf_aqi_sanmarcos.joblib"

    df = pd.read_csv(features_path, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    saved = joblib.load(model_path)
    model = saved["model"]
    feature_cols = saved["feature_cols"]

    X = df[feature_cols].values
    y = df["aqi"].values

    # Keep same 80/20 split as in train.py
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    dates_test = df["datetime"].iloc[split_idx:]

    # Baseline using aqi_lag_24 if present
    if "aqi_lag_24" in df.columns:
        y_pred_persist = df["aqi_lag_24"].iloc[split_idx:].values
    else:
        y_pred_persist = np.roll(y, 1)[split_idx:]
        y_pred_persist[0] = y_train[-1]

    baseline_mae = mean_absolute_error(y_test, y_pred_persist)
    baseline_rmse = sqrt(mean_squared_error(y_test, y_pred_persist))

    y_pred = model.predict(X_test)
    rf_mae = mean_absolute_error(y_test, y_pred)
    rf_rmse = sqrt(mean_squared_error(y_test, y_pred))

    print("=== Evaluation ===")
    print(f"Baseline MAE={baseline_mae:.3f}, RMSE={baseline_rmse:.3f}")
    print(f"RandomForest MAE={rf_mae:.3f}, RMSE={rf_rmse:.3f}")

    # Plot last 14 days of test data
    days_14 = 14
    if len(dates_test) > 24 * days_14:
        last_n = 24 * days_14
    else:
        last_n = len(dates_test)

    dates_last = dates_test.iloc[-last_n:]
    y_test_last = y_test[-last_n:]
    y_pred_last = y_pred[-last_n:]

    plt.figure(figsize=(12, 5))
    plt.plot(dates_last, y_test_last, label="Actual AQI", marker="o")
    plt.plot(dates_last, y_pred_last, label="Predicted AQI (RF)", marker="x")
    plt.xlabel("Date")
    plt.ylabel("AQI (OpenWeather 1–5 scale)")
    plt.title("Actual vs Predicted AQI (last 14 days of test set)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    fig_path = FIGURES_DIR / "aqi_pred_vs_actual_last14days.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Saved evaluation plot to {fig_path}")


def main():
    evaluate_model()


if __name__ == "__main__":
    main()
