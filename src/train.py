from math import sqrt

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from .config import PROCESSED_DATA_DIR, MODELS_DIR


def train_models():
    features_path = PROCESSED_DATA_DIR / "features_sanmarcos.csv"
    df = pd.read_csv(features_path, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    target_col = "aqi"
    feature_cols = [c for c in df.columns if c not in ["datetime", target_col]]

    X = df[feature_cols].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Baseline: persistence using aqi_lag_24 if present
    if "aqi_lag_24" in df.columns:
        y_pred_persist = df["aqi_lag_24"].iloc[len(y_train):].values
    else:
        y_pred_persist = np.roll(y, 1)[len(y_train):]
        y_pred_persist[0] = y_train[-1]

    baseline_mae = mean_absolute_error(y_test, y_pred_persist)
    baseline_rmse = sqrt(mean_squared_error(y_test, y_pred_persist))
    print(f"Baseline persistence MAE={baseline_mae:.3f}, RMSE={baseline_rmse:.3f}")

    # Random Forest
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    rf_mae = mean_absolute_error(y_test, y_pred_rf)
    rf_rmse = sqrt(mean_squared_error(y_test, y_pred_rf))
    print(f"RandomForest MAE={rf_mae:.3f}, RMSE={rf_rmse:.3f}")

    model_path = MODELS_DIR / "rf_aqi_sanmarcos.joblib"
    joblib.dump(
        {
            "model": rf,
            "feature_cols": feature_cols,
        },
        model_path,
    )
    print(f"Saved RandomForest model to {model_path}")


def main():
    train_models()


if __name__ == "__main__":
    main()
