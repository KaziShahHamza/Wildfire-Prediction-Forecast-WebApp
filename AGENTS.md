# AGENTS.md — California Wildfire Forecast App

## 1. Project Overview
This repository hosts a **California Wildfire 3-Day Forecast** web application built with **Streamlit** and a pre-trained **XGBoost** classifier (`models/xgboost_wildfire_app.pkl`). It combines daily meteorological data (**Open-Meteo**), satellite vegetation and land-surface temperature indices (**MODIS** via **Google Earth Engine**), and active fire detections (**FIRMS**).

---

## 2. Environment & Commands

- **Python Environment:** Ubuntu/Debian PEP 668 (`externally-managed-environment`) is enforced on system Python 3.12. **Always** run Python, `pip`, `streamlit`, and tests via `./venv/`:
  ```bash
  source venv/bin/activate
  # or invoke binaries directly:
  ./venv/bin/python ...
  ./venv/bin/streamlit run app.py
  ```
- **Google Earth Engine (GEE):**
  - Authenticated locally via `earthengine authenticate`.
  - Registered GEE Cloud Project ID: `wildfire-prediction-477513` (`ee.Initialize(project="wildfire-prediction-477513")`).
- **Secrets & Optional API Keys:**
  - Never hardcode API keys in source files or commit `.streamlit/secrets.toml`.
  - Optional NASA FIRMS REST API override key (`FIRMS_MAP_KEY`) should be read from `st.secrets` or `os.getenv("FIRMS_MAP_KEY", "")`.

---

## 3. Codebase Architecture

- `app.py` — Main Streamlit entrypoint. Keep page scripts direct (do not wrap the entire page in a `main()` function); keep data fetching, feature engineering, and inference logic inside `services/`.
- `models/xgboost_wildfire_app.pkl` — Joblib bundle containing `{"model": XGBClassifier, "features": list[str]}`.
- `services/`
  - `weather.py` — Queries Open-Meteo (`/v1/forecast`, `timezone="America/Los_Angeles"`) and converts metric outputs to the model's expected units.
  - `modis.py` — Queries Google Earth Engine collections `MODIS/061/MOD13Q1` (`NDVI`, `EVI`) and `MODIS/061/MOD11A1` (`LST_Day_1km`).
  - `fire.py` — Computes `fire_last_7` (active fire detections within ~25 km / `0.25°` over the past 7 days).
  - `features.py` — Derives daily and rolling features (`TEMP_RANGE`, `SEASON`, `dryness`, 3-day & 7-day rolling averages).
  - `model.py` — Loads the bundled `XGBClassifier` and feature list, returning `predict_proba(X)[0, 1]`.
  - `explain.py` *(planned in `v0.2`)* — SHAP `TreeExplainer` feature attribution helpers.

---

## 4. Model Schema & Unit Invariants (CRITICAL)

`models/xgboost_wildfire_app.pkl` requires **18 features in exact order and units**. Never rename, drop, or mix units for these columns without retraining the model:

| # | Feature | Expected Unit / Encoding | Importance | Notes / Invariants |
| :- | :--- | :--- | :---: | :--- |
| 1 | `PRECIPITATION` | **inches** (`mm / 25.4`) | 3.51% | Daily precipitation sum |
| 2 | `MAX_TEMP` | **°F** (`°C * 9/5 + 32`) | 3.15% | Daily 2m max air temperature |
| 3 | `MIN_TEMP` | **°F** (`°C * 9/5 + 32`) | 2.40% | Daily 2m min air temperature |
| 4 | `AVG_WIND_SPEED` | **mph** (`km/h * 0.621371`) | 2.50% | Daily 10m wind speed |
| 5 | `DAY_OF_YEAR` | Integer (`1–366`) | 2.46% | From ISO date |
| 6 | `MONTH` | Integer (`1–12`) | 2.14% | From ISO date |
| 7 | `NDVI` | Scaled float (`raw * 0.0001`) | 2.58% | Typical range `-0.2` to `1.0` |
| 8 | `EVI` | Scaled float (`raw * 0.0001`) | 2.44% | Typical range `-0.2` to `1.0` |
| 9 | `LST_C` | **°C** (`raw * 0.02 - 273.15`) | **6.28%** | **MUST BE CELSIUS.** If falling back to air temp (`°F`), convert via `(F - 32) * 5 / 9`! |
| 10 | `fire_last_7` | Integer count (`>= 0`) | **51.57%** | Dominant model feature; detections within ~25 km in last 7 days |
| 11 | `TEMP_RANGE` | **°F** (`MAX_TEMP - MIN_TEMP`) | 2.67% | Diurnal temperature range in °F |
| 12 | `SEASON` | Integer (`0..3`) | 2.41% | `0`: Dec–Feb, `1`: Mar–May, `2`: Jun–Aug, `3`: Sep–Nov |
| 13 | `dryness` | Float | 2.52% | `(MAX_TEMP - PRECIPITATION) / (PRECIPITATION + 1)` |
| 14 | `roll_precip_7` | **inches** | 3.14% | 7-day chronological rolling mean of `PRECIPITATION` |
| 15 | `roll_wind_7` | **mph** | 2.61% | 7-day chronological rolling mean of `AVG_WIND_SPEED` |
| 16 | `roll_temp_range_7` | **°F** | 2.56% | 7-day chronological rolling mean of `TEMP_RANGE` |
| 17 | `roll_ndvi_3` | Scaled float | 2.46% | 3-day chronological rolling mean of `NDVI` |
| 18 | `roll_evi_3` | Scaled float | 2.61% | 3-day chronological rolling mean of `EVI` |

### Pipeline Guardrails
1. **No Duplicate-Date Rolling Mutation:** Rolling features (`roll_*`) must be computed on a **chronologically sorted, `DATE`-deduplicated** daily series (using Open-Meteo `past_days=7` + `forecast_days=3`), never by blindly appending forecast rows to a CSV on every Streamlit rerun.
2. **MODIS Spatial/Temporal Robustness:** Single-pixel MODIS `LST_Day_1km` queries return `None` under cloud cover. Buffer point geometries (e.g. `5000m`) and filter to a recent lookback window before reducing.

---

## 5. Streamlit Development Conventions

Follow the installed Streamlit agent skill (`.agents/skills/developing-with-streamlit/SKILL.md`):
- **Caching:** Wrap model/explainer/GEE initialization in `@st.cache_resource` and external data fetchers (Open-Meteo, MODIS, FIRMS) in `@st.cache_data(ttl=3600)`.
- **No Deprecated Width Flags:** Never use `use_container_width=True`; use `width="stretch"` or `width="content"`.
- **Native UI First:** Prefer `st.container(border=True)`, `st.metric`, `st.badge`, `st.pills`, `st.dataframe` (with `st.column_config`), and `.streamlit/config.toml` theming over raw `st.markdown(..., unsafe_allow_html=True)` HTML/CSS blocks.
- **Accessibility:** Always supply meaningful widget labels, descriptive `alt=` text where supported, and sentence casing.
- **Verification:** Test edits via `st.testing.v1.AppTest` or a headless Streamlit agent-API server (`--server.headless=true --server.enableAgentApi=true`) and check console logs for warnings before marking work complete.

---

## 6. Git & Release Hygiene

- **Protected `main` Branch Policy:**
  - **Never commit directly to `main`.** All changes must be developed on short-lived feature/fix/docs branches (`feat/<topic>`, `fix/<topic>`, `docs/<topic>`) and integrated into `main` via a Pull Request (use `github-mcp-server` to open PRs).
  - A local `.git/hooks/pre-commit` hook blocks direct commits on `main` (while still permitting merges from feature branches). GitHub Branch Protection is intentionally left off.
- **Deployment & Cloud Auth:**
  - Local GEE auth uses `earthengine authenticate` + `wildfire-prediction-477513`; cloud deployments (Streamlit Community Cloud / Render) should initialize Earth Engine via `ee.ServiceAccountCredentials` from `st.secrets["GEE_SERVICE_ACCOUNT"]` or env var.
- **Archived Branches:** Historical/legacy branches are preserved under the `archive/*` namespace (e.g., `archive/main-v0`, `archive/feature_01`, `archive/feature_10`) rather than deleted, keeping active branch lists clean without losing history.
- **Ignored Paths:** Never commit `venv/`, `__pycache__/`, `*.py[cod]`, `.streamlit/secrets.toml`, `.agents/skills/developing-with-streamlit`, or `.claude/skills/developing-with-streamlit`.
- **Atomic Commits & Tags:** Keep commits scoped to a single logical layer (`fix(...)`, `feat(...)`, `perf(...)`, `refactor(...)`, `docs(...)`, `test(...)`) and tag verified milestones (`v0.0.1-xgboost`, `v0.1.0-baseline`, `v0.2.0`).
