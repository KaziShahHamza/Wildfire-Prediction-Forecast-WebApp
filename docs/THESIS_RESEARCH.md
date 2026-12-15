# Final-Year Thesis Research Background

This application is the live deployment of my **final-year undergraduate thesis research** on **short-term wildfire risk prediction in California**.

---

## 1. Research Workflow

1. **Multi-Source Data Collection**
   - **Meteorological Observations:** Daily precipitation, 2 m max/min air temperature, and 10 m wind speed.
   - **NASA MODIS Satellite Indices:** Vegetation greenness (`NDVI`, `EVI` from `MOD13Q1`) and daytime land surface temperature (`LST_C` from `MOD11A1`).
   - **NASA FIRMS Active Fire Detections:** Historical thermal hotspot detections (`T21`) aggregated into a 7-day spatial proximity count (`fire_last_7` within ~25 km).
2. **Data Merging & Feature Engineering**
   - Aligned and merged meteorological, satellite vegetation/thermal, and active-fire records by date and geographic coordinates.
   - Engineered **18 features** capturing instantaneous conditions, calendar seasonality (`DAY_OF_YEAR`, `MONTH`, `SEASON`), diurnal temperature range (`TEMP_RANGE`), moisture stress (`dryness`), and chronological rolling windows (`roll_precip_7`, `roll_wind_7`, `roll_temp_range_7`, `roll_ndvi_3`, `roll_evi_3`).
3. **Model Training, Evaluation & Selection**
   - Trained and benchmarked multiple supervised classifiers on the merged historical dataset.
   - Selected **XGBoost (`XGBClassifier`)** as the best-performing model for live deployment (`models/xgboost_wildfire_app.pkl`) based on predictive performance, calibration, and compatibility with exact `shap.TreeExplainer` attributions.
4. **Live App Implementation**
   - Replicated the exact 18-feature schema and unit invariants (`°F`, `inches`, `mph`, `LST_C` in `°C`) in a stateless live pipeline powered by **Open-Meteo**, **Google Earth Engine (MODIS & FIRMS)**, and **Streamlit**.

---

## 2. Live 18-Feature Model Schema

| # | Feature | Unit / Encoding | Source |
| :- | :--- | :--- | :--- |
| 1 | `PRECIPITATION` | inches (`mm / 25.4`) | Open-Meteo |
| 2 | `MAX_TEMP` | °F (`°C × 9/5 + 32`) | Open-Meteo |
| 3 | `MIN_TEMP` | °F (`°C × 9/5 + 32`) | Open-Meteo |
| 4 | `AVG_WIND_SPEED` | mph (`km/h × 0.6214`) | Open-Meteo |
| 5 | `DAY_OF_YEAR` | Integer (`1–366`) | Calendar |
| 6 | `MONTH` | Integer (`1–12`) | Calendar |
| 7 | `NDVI` | Scaled float (`raw × 0.0001`) | NASA MODIS (`MOD13Q1`) |
| 8 | `EVI` | Scaled float (`raw × 0.0001`) | NASA MODIS (`MOD13Q1`) |
| 9 | `LST_C` | °C (`raw × 0.02 − 273.15`) | NASA MODIS (`MOD11A1`) |
| 10 | `fire_last_7` | Integer count (`>= 0`, 25 km, 7d) | NASA FIRMS (`T21`) |
| 11 | `TEMP_RANGE` | °F (`MAX_TEMP − MIN_TEMP`) | Engineered |
| 12 | `SEASON` | Integer (`0–3`) | Engineered |
| 13 | `dryness` | Float `(MAX_TEMP − PRECIP) / (PRECIP + 1)` | Engineered |
| 14 | `roll_precip_7` | inches (7-day rolling mean) | Engineered |
| 15 | `roll_wind_7` | mph (7-day rolling mean) | Engineered |
| 16 | `roll_temp_range_7` | °F (7-day rolling mean) | Engineered |
| 17 | `roll_ndvi_3` | Scaled float (3-day rolling mean) | Engineered |
| 18 | `roll_evi_3` | Scaled float (3-day rolling mean) | Engineered |
