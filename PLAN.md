# PLAN.md — Wildfire Forecast v0.2 Fix & Modernization Plan

## 1. Baseline & Tag Summary

- **`v0.0.1-xgboost` (`f7c27a5`)** — Historical milestone where the bundled XGBoost model (`models/xgboost_wildfire_app.pkl`) was introduced.
- **`v0.1.0-baseline` (`9ee5921` on `feature_10`)** — Working local baseline with `.gitignore`, untracked `__pycache__/`, Google Earth Engine project `wildfire-prediction-477513` initialization, and non-crashing FIRMS fallback.
- **Active Development Branch:** `fix/v0.2-pipeline` (branched from `v0.1.0-baseline`), targeting release tag **`v0.2.0`**.

---

## 2. Diagnosed Defects in `v0.1.0-baseline`

1. **`LST_C` Unit Mismatch Bug (`services/features.py`):** When MODIS `LST_Day_1km` returns `None` (cloudy pixel), the fallback assigns `(MAX_TEMP + MIN_TEMP) / 2` in **Fahrenheit** (`~53–66 °F`) directly into `LST_C` (**Celsius**), tricking the model's #2 feature (`6.28%` importance) into seeing `53–66 °C` (`128–151 °F`) ground temperatures in winter.
2. **Zeroed `fire_last_7` Dominant Feature (`services/fire.py`):** `fire_last_7` carries **`51.57%`** of the XGBoost model's importance. Without a NASA FIRMS `MAP_KEY`, the legacy CSV endpoint fails (`HTTP 400`) and falls back to `0`, pinning predictions near `0.1%–0.2%`.
3. **Corrupted 7-Day Rolling History & 3-Day-Only Chart (`app.py`, `services/weather.py`, `services/features.py`):**
   - `fetch_weather_forecast` only fetches `forecast_days=3` and no historical days (`past_days=0`), so the trend chart only displays 3 days.
   - `update_history` appends all 3 forecast rows to `data_store/history_<city>.csv` on **every page load without deduplicating by `DATE`**, corrupting `roll_precip_7`, `roll_wind_7`, and `roll_temp_range_7` with repeated future dates and stale rows.
4. **Urban Concrete Coordinates (`app.py`):** Hardcoded downtown Los Angeles `(34.05, -118.25)` and downtown San Francisco `(37.77, -122.42)` sample urban pavement (`NDVI ~ 0.07–0.14`) rather than California wildland-urban interface (WUI) vegetation zones.
5. **Lack of Explainability, Uncached Calls & UI Bugs (`app.py`, `services/model.py`):**
   - No `@st.cache_data` / `@st.cache_resource`, causing 15+ second reloads on every interaction.
   - `Confidence` formula in expander docs (`1 - |0.5 - PROB| * 2`) contradicts code (`|prob - 0.5| * 2`) and rounds `99.6%` to a misleading `100.0%`.
   - `shap` is installed in `requirements.txt` but unused.
   - Duplicate `Latest Environmental Features` subheader, unindented `Historical Rolling Features` block outside `city_cols`, raw inline HTML blocks, and deprecated `use_container_width=True`.

---

## 3. Commit-by-Commit Execution Plan (`fix/v0.2-pipeline` → `v0.2.0`)

### Commit 1 — `docs: add AGENTS.md and commit-by-commit v0.2 fix plan` *(Current)*
- **Files:** `AGENTS.md`, `PLAN.md`
- **Goal:** Document environment setup, strict 18-feature model schema & unit invariants, Streamlit standards, and this commit-by-commit roadmap.

---

### Commit 2 — `fix(modis,features): fix LST_C Celsius conversion, buffer MODIS GEE queries, and add cloud service-account init`
- **Files:** `services/modis.py`, `services/features.py`
- **Changes:**
  - Move `ee.Initialize(project="wildfire-prediction-477513")` into an idempotent initializer function instead of top-level import side effect, with cloud-ready fallback to `ee.ServiceAccountCredentials` (reading from `st.secrets["GEE_SERVICE_ACCOUNT"]` or env var) for Streamlit Community Cloud / Render deployment.
  - Buffer query points (`point.buffer(5000)`) and filter MODIS collections (`MOD13Q1`, `MOD11A1`) to a recent lookback window (e.g., last 30 days) so cloudy single pixels don't return `None` or outdated imagery.
  - Fix the `LST_C` fallback in `services/features.py` to convert Fahrenheit air temperatures to Celsius:
    ```python
    (((row["MAX_TEMP"] + row["MIN_TEMP"]) / 2.0) - 32.0) * (5.0 / 9.0)
    ```
- **Verification:** Confirm `LST_C` for California regions falls in realistic Celsius ranges (`~10–35 °C`) even when `LST_Day_1km` is masked, and verify local GEE init still works seamlessly.

---

### Commit 3 — `feat(fire): query GEE FIRMS active fires by default with optional API key override`
- **Files:** `services/fire.py`
- **Changes:**
  - Default `fetch_fire_last_7(lat, lon, radius_deg=0.25)` to query Google Earth Engine's `ee.ImageCollection("FIRMS")` (`T21` active fire brightness band) over the past 7 days within a ~25 km bounding region—requiring **zero extra API keys**.
  - Support optional NASA FIRMS bounding-box REST API override (`/api/area/csv/{MAP_KEY}/VIIRS_SNPP_NRT/{west},{south},{east},{north}/7`) when `FIRMS_MAP_KEY` is provided in `st.secrets` or environment variables.
  - Return structured metadata (fire pixel/detection count + data source status) while preserving integer count compatibility for `fire_last_7`.
- **Verification:** Run `fetch_fire_last_7` against live GEE `FIRMS` for multiple California coordinates and verify non-crashing integer counts.

---

### Commit 4 — `fix(weather,features): fetch 7 past + 3 forecast days and compute rolling features in memory`
- **Files:** `services/weather.py`, `services/features.py`
- **Changes:**
  - Update `services/weather.py` to request `past_days=7` and `forecast_days=3` (10 chronological days total) from Open-Meteo `/v1/forecast` in a single request, labeling rows as `"Historical"` vs `"Forecast"`.
  - Refactor `services/features.py` into a pure, stateless DataFrame pipeline (`build_feature_timeseries(weather_days, modis, fire_last_7)`) that:
    1. Sorts by `DATE` and drops any duplicate dates (`drop_duplicates(subset=["DATE"], keep="last")`).
    2. Computes `TEMP_RANGE`, `SEASON`, `LST_C` (Celsius), `dryness`, and true chronological `roll_precip_7`, `roll_wind_7`, `roll_temp_range_7`, `roll_ndvi_3`, and `roll_evi_3`.
  - Stop mutating `data_store/history_*.csv` on every Streamlit rerun.
- **Verification:** Assert 10 unique consecutive dates per location with accurate 7-day rolling means and zero duplicate dates across repeated runs.

---

### Commit 5 — `perf(cache): cache XGBoost model, GEE initialization, and external API calls`
- **Files:** `services/model.py`, `services/modis.py`, `services/fire.py`, `services/weather.py`
- **Changes:**
  - Decorate model bundle loading (`load_model_bundle()`) and GEE client initialization with `@st.cache_resource`.
  - Decorate weather (`ttl=1800`), MODIS (`ttl=3600`), and FIRMS (`ttl=1800`) fetchers with `@st.cache_data` so page reruns and UI toggles execute instantaneously.
- **Verification:** Measure initial load vs cached rerun latency and confirm cached reruns make zero redundant network calls.

---

### Commit 6 — `feat(locations): add California WUI wildfire presets, custom coordinates, and risk map`
- **Files:** `services/locations.py` *(new)*, `app.py`
- **Changes:**
  - Add curated California Wildland-Urban Interface (WUI) preset locations with real vegetation cover:
    - *LA Foothills / Angeles NF* `(34.22, -118.17)`
    - *Napa / Sonoma Foothills* `(38.50, -122.47)`
    - *Santa Barbara Foothills* `(34.46, -119.71)`
    - *Shasta / Redding WUI* `(40.63, -122.49)`
    - *East Bay Hills (Oakland/Berkeley)* `(37.88, -122.22)`
  - Render `st.pills(..., selection_mode="multi")` (defaulting to 2 regions) plus an optional custom `(Latitude, Longitude)` input form.
  - Add an interactive California overview map (`st.pydeck_chart` / `st.map`) color-coded by predicted wildfire risk.
- **Verification:** Switch presets and custom coordinates in the UI and confirm `NDVI`/`EVI` and risk map markers update accurately.

---

### Commit 7 — `feat(explain): add per-region SHAP feature driver explanations`
- **Files:** `services/explain.py` *(new)*, `app.py`
- **Changes:**
  - Build a cached `shap.TreeExplainer` over the loaded `XGBClassifier` (`shap` is already in `requirements.txt`).
  - For each selected region's forecast, compute SHAP values across the 18 features and render a clean top-drivers bar chart showing which factors (e.g., `fire_last_7`, `LST_C`, `dryness`, `roll_precip_7`, `MAX_TEMP`) push wildfire risk up or down.
- **Verification:** Confirm SHAP attributions sum consistently with model log-odds and render without warnings.

---

### Commit 8 — `refactor(ui,test,docs): modernize Streamlit dashboard, 10-day trend chart, update README, and add AppTest suite`
- **Files:** `app.py`, `README.md`, `.streamlit/config.toml` *(new)*, `tests/test_app.py` *(new)*
- **Changes:**
  - Replace raw `unsafe_allow_html=True` cards/tables and deprecated `use_container_width=True` with native Streamlit layout (`st.container(border=True)`, `st.metric`, `st.badge`, `st.dataframe` with `st.column_config`, `width="stretch"`).
  - Fix the duplicate `Latest Environmental Features` header, column indentation bug, and misleading `Confidence: 100.0%` copy (replace or clarify as *Decision Margin / Extremity* with 1-decimal precision and consistent formula docs).
  - Upgrade the trend chart to plot the full **10-day timeline (past 7 days historical + 3-day forecast)** so historical context and forecast trajectory appear together.
  - Update `README.md` to document the completed `v0.2.0` features, WUI presets, SHAP explainability, 10-day forecast architecture, and Streamlit Community Cloud / Render deployment instructions (`GEE_SERVICE_ACCOUNT` secret setup).
  - Add `.streamlit/config.toml` theme and automated smoke/unit tests (`st.testing.v1.AppTest` + feature pipeline tests), verify via the running Streamlit server, open PR #2 (`fix/v0.2-pipeline` → `main` via `github-mcp-server`), merge into `main`, tag **`v0.2.0`**, and deploy live.
