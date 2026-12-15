# California Wildfire 3-Day Forecast

A **Streamlit** web application powered by a pre-trained **XGBoost** classifier (`models/xgboost_wildfire_app.pkl`) that estimates 3-day wildfire occurrence probabilities across California using live meteorological forecasts, MODIS satellite vegetation & land-surface temperature indices, and recent active fire detections.

> [!NOTE]
> This README reflects the **`v0.1.0-baseline`** state of the app. Active pipeline fixes, SHAP explainability, California WUI presets, and UI modernization are tracked commit-by-commit in [`PLAN.md`](PLAN.md) (`fix/v0.2-pipeline` → `v0.2.0`), and this README will be updated once `v0.2.0` is complete.

---

## Architecture & Data Sources

| Layer | File | Source / Purpose |
| :--- | :--- | :--- |
| **UI Entrypoint** | `app.py` | Streamlit dashboard displaying probability cards, trend charts, and environmental features |
| **Weather** | `services/weather.py` | **Open-Meteo API** (`/v1/forecast`, `America/Los_Angeles`) — precipitation, max/min temperature, wind speed |
| **Satellite Indices** | `services/modis.py` | **Google Earth Engine** (`MODIS/061/MOD13Q1` for `NDVI`/`EVI`, `MODIS/061/MOD11A1` for `LST_Day_1km`) |
| **Active Fires** | `services/fire.py` | **FIRMS** active fire detections within ~25 km (`0.25°`) over the past 7 days (`fire_last_7`) |
| **Feature Pipeline** | `services/features.py` | Derives `TEMP_RANGE`, `SEASON`, `dryness`, and 3-day / 7-day rolling averages |
| **ML Inference** | `services/model.py` | Loads bundled `XGBClassifier` + 18-feature schema from `models/xgboost_wildfire_app.pkl` |

---

## Model Overview

The bundled `XGBClassifier` (`models/xgboost_wildfire_app.pkl`) consumes **18 engineered features**:
- **Meteorological (US customary units):** `PRECIPITATION` (inches), `MAX_TEMP` (°F), `MIN_TEMP` (°F), `AVG_WIND_SPEED` (mph), `TEMP_RANGE` (°F), `dryness`, plus 7-day rolling means (`roll_precip_7`, `roll_wind_7`, `roll_temp_range_7`).
- **Satellite (MODIS):** `NDVI`, `EVI`, `LST_C` (°C), plus 3-day rolling means (`roll_ndvi_3`, `roll_evi_3`).
- **Temporal & Fire History:** `DAY_OF_YEAR`, `MONTH`, `SEASON` (`0–3`), and `fire_last_7` (top feature at **51.57%** model importance).

See [`AGENTS.md`](AGENTS.md) for the complete feature schema and unit invariants.

---

## Local Setup & Running the App

### 1. Create and Activate a Virtual Environment
On Ubuntu/Debian (Python 3.12+), always install dependencies inside a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Authenticate Google Earth Engine
MODIS satellite queries require Google Earth Engine authentication with a registered Cloud Project (`wildfire-prediction-477513`):

```bash
earthengine authenticate
```

### 3. (Optional) Set NASA FIRMS API Key
To query the NASA FIRMS REST API directly instead of using the fallback:

```bash
export FIRMS_MAP_KEY="your_nasa_firms_map_key"
```

### 4. Run Streamlit
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Git & Branching Workflow

- **`main` is protected:** Never commit directly to `main`. All changes must be made on a dedicated feature/fix branch (`feat/*`, `fix/*`, `docs/*`) and merged into `main` via a merge/Pull Request.
- **Archived Branches:** Legacy experimental branches are preserved under the `archive/*` namespace so no commit history is lost while keeping active branches clean.
- **Release Milestones:** Key states are tagged (`v0.0.1-xgboost`, `v0.1.0-baseline`, upcoming `v0.2.0`).

---

## Upcoming `v0.2.0` Roadmap

Planned fixes and enhancements (tracked commit-by-commit in [`PLAN.md`](PLAN.md)):
1. Fix `LST_C` Fahrenheit-to-Celsius fallback conversion & buffer MODIS Earth Engine queries.
2. Query Google Earth Engine `FIRMS` (`ee.ImageCollection("FIRMS")`) by default for `fire_last_7` (zero extra API key required).
3. Fetch `past_days=7` + `forecast_days=3` from Open-Meteo for true in-memory 7-day rolling features and a 10-day trend chart.
4. Add `@st.cache_resource` / `@st.cache_data` caching across model & API calls.
5. Add California Wildland-Urban Interface (WUI) location presets, custom coordinates, and an interactive risk map.
6. Add per-region **SHAP** feature-driver explanations and modernize the Streamlit UI.
