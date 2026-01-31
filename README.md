# San Marcos AQI Forecasting

## Project overview

Predict 24-hour ahead Air Quality Index (AQI) for San Marcos, Texas using historical air pollution data and weather variables.

- City: San Marcos, TX (lat 29.890661, lon -97.911530)
- Target: Next-day AQI (regression on AQI value; optional classification into categories)
- Data: OpenWeather Air Pollution API (AQI + pollutant components), plus weather APIs.

## Data sources

- OpenWeather Air Pollution API (historical endpoint: `/air_pollution/history`).  
- OpenWeather weather APIs (current, forecast, historical) for meteorology.

## Pipeline

1. `src/fetch_data.py`  
   - Download historical AQI + pollutant components for San Marcos.
   - Save raw JSON/CSV to `data/raw/`.

2. `src/make_features.py`  
   - Load raw data, create time features (hour, weekday, month).
   - Create lag features for AQI and pollutants.
   - Save feature matrix to `data/processed/`.

3. `src/train.py`  
   - Train baseline (persistence) and ML models (RandomForest, XGBoost/LightGBM).
   - Save trained models and scalers to `models/` (to be created).

4. `src/evaluate.py`  
   - Load models and test set.
   - Compute MAE, RMSE (and accuracy/F1 if classification).
   - Generate plots (predicted vs actual AQI).

## How to run

1. Create and activate a virtual environment.

2. Install dependencies:

```bash
pip install -r requirements.txt

3. Create a .env file based on .env.example and add your OpenWeather API key.

Run the pipeline:

bash
python -m src.fetch_data
python -m src.make_features
python -m src.train
python -m src.evaluate