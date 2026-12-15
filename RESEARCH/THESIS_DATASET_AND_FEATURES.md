# Thesis Dataset, Merging & Feature Engineering

This document summarizes **Chapter 2** of [`thesis-wildfire-prediction-2026.pdf`](thesis/thesis-wildfire-prediction-2026.pdf): how multi-source environmental data across **California** was collected, aligned by date, cleaned, and engineered into the **18-feature schema** used by the live application.

---

## 1. Study Area & Historical Wildfire Patterns

**California** was selected for its Mediterranean climate (hot, dry summers and wet winters), diverse ecological zones, and rich long-term environmental records. A 20-year historical analysis (**2002–2021**) revealed strong inter-annual variability with an upward trend in recent years and a pronounced peak during **late summer and early autumn**.

### 20-Year Wildfire Trend (2002–2021)
<img src="thesis/assets/20-year-wildfire-trend.png" alt="20-Year Wildfire Trend in California" width="820" />

### Seasonal Wildfire Distribution
<img src="thesis/assets/seasonal-wildfire-distribution.png" alt="Seasonal Wildfire Distribution in California" width="820" />

---

## 2. Multi-Source Data Collection & Merging

Raw datasets from three distinct domains were aligned at a **daily temporal resolution** and merged using the calendar **date** as the common key:

1. **Meteorological Data:** Daily precipitation (`PRECIPITATION`), 2 m maximum & minimum air temperature (`MAX_TEMP`, `MIN_TEMP`), and 10 m wind speed (`AVG_WIND_SPEED`).
2. **NASA MODIS Satellite Indices:**
   - **NDVI** (`(NIR - Red) / (NIR + Red)`) and **EVI** from `MOD13Q1` for vegetation greenness and canopy fuel density.
   - **Land Surface Temperature (`LST_C`)** from `MOD11A1` capturing radiative surface heat in °C.
3. **Fire Occurrence & Rolling History:** Historical fire detections used to construct the binary target (`Fire-Start-Day` $\in \{0, 1\}$) and the 7-day rolling active-fire count (`fire_last_7`).

### Methodological Pipeline (Stage 1)
<img src="thesis/assets/methodology-pipeline-stage-1.png" alt="Thesis Methodological Pipeline Stage 1" width="820" />

### Methodological Pipeline (Stage 2)
<img src="thesis/assets/methodology-pipeline-stage-2.png" alt="Thesis Methodological Pipeline Stage 2" width="820" />

---

## 3. Data Balance & Feature Correlations

Wildfire occurrence days are naturally imbalanced relative to non-fire days, informing both evaluation strategy (ROC-AUC, PR-AUC, F1, Recall) and correlation analysis across meteorological and satellite predictors.

### Dataset Class Balance
<img src="thesis/assets/dataset-class-balance.png" alt="Wildfire Dataset Class Balance" width="760" />

### Feature Correlation Matrix
<img src="thesis/assets/feature-correlation-matrix.png" alt="Feature Correlation Matrix" width="820" />

---

## 4. Exact 18-Feature Production Schema

The live Streamlit app (`services/features.py`) reproduces the exact 18 features and units on which `models/xgboost_wildfire_app.pkl` was trained:

| # | Feature | Unit / Encoding | Source |
| :- | :--- | :--- | :--- |
| 1 | `PRECIPITATION` | inches (`mm / 25.4`) | Meteorological / Open-Meteo |
| 2 | `MAX_TEMP` | °F (`°C × 9/5 + 32`) | Meteorological / Open-Meteo |
| 3 | `MIN_TEMP` | °F (`°C × 9/5 + 32`) | Meteorological / Open-Meteo |
| 4 | `AVG_WIND_SPEED` | mph (`km/h × 0.6214`) | Meteorological / Open-Meteo |
| 5 | `DAY_OF_YEAR` | Integer (`1–366`) | Calendar |
| 6 | `MONTH` | Integer (`1–12`) | Calendar |
| 7 | `NDVI` | Scaled float (`raw × 0.0001`) | NASA MODIS (`MOD13Q1`) |
| 8 | `EVI` | Scaled float (`raw × 0.0001`) | NASA MODIS (`MOD13Q1`) |
| 9 | `LST_C` | °C (`raw × 0.02 − 273.15`) | NASA MODIS (`MOD11A1`) |
| 10 | `fire_last_7` | Integer count (`>= 0`, ~25 km, 7d) | NASA FIRMS (`T21`) |
| 11 | `TEMP_RANGE` | °F (`MAX_TEMP − MIN_TEMP`) | Engineered |
| 12 | `SEASON` | Integer (`0`: Winter, `1`: Spring, `2`: Summer, `3`: Fall) | Engineered |
| 13 | `dryness` | Float `(MAX_TEMP − PRECIP) / (PRECIP + 1)` | Engineered |
| 14 | `roll_precip_7` | inches (7-day rolling mean) | Engineered |
| 15 | `roll_wind_7` | mph (7-day rolling mean) | Engineered |
| 16 | `roll_temp_range_7` | °F (7-day rolling mean) | Engineered |
| 17 | `roll_ndvi_3` | Scaled float (3-day rolling mean) | Engineered |
| 18 | `roll_evi_3` | Scaled float (3-day rolling mean) | Engineered |
