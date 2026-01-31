import pandas as pd
from pathlib import Path
from .config import RAW_DATA_DIR, PROCESSED_DATA_DIR

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    return df

def add_lag_features(df: pd.DataFrame, lags=(1, 2, 3, 6, 12, 24)) -> pd.DataFrame:
    df = df.copy().sort_values("datetime")
    for lag in lags:
        df[f"aqi_lag_{lag}"] = df["aqi"].shift(lag)
    return df

def build_features():
    src = RAW_DATA_DIR / "air_pollution_sanmarcos.csv"
    df = pd.read_csv(src, parse_dates=["datetime"])
    df = add_time_features(df)
    df = add_lag_features(df)
    df = df.dropna().reset_index(drop=True)

    out_path = PROCESSED_DATA_DIR / "features_sanmarcos.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved features to {out_path} with shape {df.shape}")

def main():
    build_features()

if __name__ == "__main__":
    main()
