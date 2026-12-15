# California Wildfire 3-Day Forecast (`v0.2.0`)

A **Streamlit** web application powered by a pre-trained **XGBoost** classifier (`models/xgboost_wildfire_app.pkl`) that estimates 3-day wildfire occurrence probabilities across California Wildland-Urban Interface (WUI) regions using live 10-day meteorological data, MODIS satellite vegetation & land-surface temperature indices, 7-day active fire detections, and per-region **SHAP** feature explanations.

---

## Key Features (`v0.2.0`)

- **California WUI Presets + Custom Coordinates:** Monitor five curated wildland-urban interface zones (*LA Foothills / Angeles NF*, *Napa / Sonoma Foothills*, *Santa Barbara Foothills*, *Shasta / Redding WUI*, *East Bay Hills*) or add any custom California `(Latitude, Longitude)` point.
- **Interactive Risk Overview Map:** Color-coded PyDeck scatterplot overview of peak 3-day wildfire probability, 7-day active fires, NDVI, and LST (°C).
- **10-Day Timeline (7d History + 3d Forecast):** Fetches `past_days=7` + `forecast_days=3` from Open-Meteo in a single request and computes stateless, date-deduplicated rolling features in memory (zero CSV mutation).
- **Zero-Key Active Fire Detection:** Queries Google Earth Engine's `FIRMS` (`T21`) collection by default for `fire_last_7`, with optional NASA FIRMS REST API (`FIRMS_MAP_KEY`) override.
- **Cloud-Robust MODIS Queries & Fixed `LST_C` Units:** Uses 5 km buffered recent mosaics over `MOD13Q1` and `MOD11A1`, with a proper Fahrenheit-to-Celsius air-temperature fallback when pixels are cloud-masked.
- **SHAP Feature Explanations:** Cached `shap.TreeExplainer` renders per-region top risk drivers (log-odds impact) for the peak forecast day.
- **Cached & Modern Native UI:** `@st.cache_resource` / `@st.cache_data` caching, Apache ECharts (`st.echarts_chart`), native cards/metrics/badges, dual light/dark `.streamlit/config.toml` theme, and headless `AppTest` coverage.

---

## Architecture & Data Sources

| Layer | File | Source / Purpose |
| :--- | :--- | :--- |
| **UI Entrypoint** | `app.py` | Streamlit dashboard with WUI selector, risk map, KPI strip, 10-day ECharts trend, and SHAP drivers |
| **Locations & Map** | `services/locations.py` | Curated California WUI presets, risk-band classification, and PyDeck overview map builder |
| **Weather** | `services/weather.py` | **Open-Meteo API** (`/v1/forecast`, `past_days=7`, `forecast_days=3`, `America/Los_Angeles`) |
| **Satellite Indices** | `services/modis.py` | **Google Earth Engine** 5 km buffered recent mosaics (`MODIS/061/MOD13Q1`, `MODIS/061/MOD11A1`) + cloud service-account init |
| **Active Fires** | `services/fire.py` | **Google Earth Engine `FIRMS`** (`T21`) over past 7 days (~25 km), with optional `FIRMS_MAP_KEY` REST override |
| **Feature Pipeline** | `services/features.py` | Stateless, date-deduplicated 18-feature pipeline (`TEMP_RANGE`, `SEASON`, `LST_C`, `dryness`, 3d/7d rolling means) |
| **ML Inference** | `services/model.py` | Cached `XGBClassifier` + 18-feature schema (`models/xgboost_wildfire_app.pkl`) |
| **Explainability** | `services/explain.py` | Cached `shap.TreeExplainer` log-odds attributions and diverging bar-chart spec |
| **Theme** | `.streamlit/config.toml` | Dual light/dark editorial theme with accessible chart palettes |
| **Tests** | `tests/test_app.py` | Unit tests for feature/SHAP invariants + `st.testing.v1.AppTest` UI smoke tests |

---

## Model Overview

The bundled `XGBClassifier` (`models/xgboost_wildfire_app.pkl`) consumes **18 engineered features**:
- **Meteorological (US customary units):** `PRECIPITATION` (inches), `MAX_TEMP` (°F), `MIN_TEMP` (°F), `AVG_WIND_SPEED` (mph), `TEMP_RANGE` (°F), `dryness`, plus 7-day rolling means (`roll_precip_7`, `roll_wind_7`, `roll_temp_range_7`).
- **Satellite (MODIS):** `NDVI`, `EVI`, `LST_C` (°C), plus 3-day rolling means (`roll_ndvi_3`, `roll_evi_3`).
- **Temporal & Fire History:** `DAY_OF_YEAR`, `MONTH`, `SEASON` (`0–3`), and `fire_last_7` (top feature at **51.57%** model importance).

See [`AGENTS.md`](AGENTS.md) for the complete 18-feature schema and unit invariants.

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
MODIS satellite and default FIRMS fire queries require Google Earth Engine authentication with a registered Cloud Project (`wildfire-prediction-477513`):

```bash
earthengine authenticate
```

### 3. (Optional) Set NASA FIRMS API Key
To query the NASA FIRMS VIIRS REST API instead of the default GEE `FIRMS` collection:

```bash
export FIRMS_MAP_KEY="your_nasa_firms_map_key"
```

### 4. Run Streamlit & Tests
```bash
./venv/bin/streamlit run app.py
```

Run the automated unit & `AppTest` suite:
```bash
./venv/bin/python -m unittest discover -s tests -v
```

---

## Cloud Deployment (Streamlit Community Cloud / Render)

Because cloud hosts cannot run interactive `earthengine authenticate`, `services/modis.py` automatically initializes Earth Engine via a Google Cloud **Service Account** when `GEE_SERVICE_ACCOUNT` is provided:

1. In Google Cloud Console (project `wildfire-prediction-477513`), create a Service Account with **Earth Engine Resource Viewer** access and download its JSON key.
2. **Streamlit Community Cloud:**
   - Connect `KaziShahHamza/Wildfire-Prediction-Forecast-WebApp` (`main` branch, entrypoint `app.py`).
   - Add the service account JSON to **App Settings → Secrets** using either `[GEE]` with a `credentials` JSON string (recommended):
     ```toml
     [GEE]
     credentials = '''
     {
       "type": "service_account",
       "project_id": "wildfire-prediction-477513",
       "private_key_id": "...",
       "private_key": "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n",
       "client_email": "...@wildfire-prediction-477513.iam.gserviceaccount.com",
       "client_id": "...",
       "token_uri": "https://oauth2.googleapis.com/token"
     }
     '''
     ```
     or a `[GEE_SERVICE_ACCOUNT]` TOML table.
   - *(Optional)* Add `FIRMS_MAP_KEY = "your_key"` in the same Secrets panel.
3. **Render (Web Service):**
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - Set environment variable `GEE_SERVICE_ACCOUNT` to the single-line JSON string of your service account key (and optionally `FIRMS_MAP_KEY`).

---

## Git & Release Hygiene

- **`main` is protected:** All work is developed on feature/fix branches (`fix/v0.2-pipeline`) and merged via Pull Requests.
- **Archived Branches:** Legacy experimental branches are preserved under `archive/*`.
- **Release Milestones:** `v0.0.1-xgboost` → `v0.1.0-baseline` → `v0.2.0`.
