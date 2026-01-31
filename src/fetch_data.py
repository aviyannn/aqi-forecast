import time
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from pathlib import Path
from .config import OPENWEATHER_API_KEY, CITY_LAT, CITY_LON, RAW_DATA_DIR

BASE_URL = "http://api.openweathermap.org/data/2.5/air_pollution/history"

def fetch_air_quality_history(
    days_back: int = 30,
    chunk_days: int = 5,
) -> pd.DataFrame:
    """
    Fetch historical air pollution data for San Marcos from OpenWeather.
    """
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days_back)

    records = []

    cur_start = start_dt
    while cur_start < end_dt:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_dt)

        params = {
            "lat": CITY_LAT,
            "lon": CITY_LON,
            "start": int(cur_start.timestamp()),
            "end": int(cur_end.timestamp()),
            "appid": OPENWEATHER_API_KEY,
        }

        resp = requests.get(BASE_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

        for item in data.get("list", []):
            dt = datetime.fromtimestamp(item["dt"], tz=timezone.utc)
            aqi = item["main"]["aqi"]
            comps = item["components"]
            row = {"datetime": dt, "aqi": aqi, **comps}
            records.append(row)

        cur_start = cur_end
        time.sleep(1)  # be gentle with the API

    df = pd.DataFrame(records).sort_values("datetime").reset_index(drop=True)
    return df

def main():
    df = fetch_air_quality_history(days_back=60)
    out_path = RAW_DATA_DIR / "air_pollution_sanmarcos.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")

if __name__ == "__main__":
    main()
