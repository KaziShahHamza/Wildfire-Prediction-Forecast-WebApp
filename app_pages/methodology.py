"""
California Wildfire Forecast — Page 3: How It Works & Model Guide.

Explains the end-to-end live architecture (with `assets/architecture.svg`),
the 4-step live data fetching, unit conversion, rolling feature engineering,
and XGBoost + SHAP inference pipeline, risk bands, model confidence formula,
the 18-feature XGBoost schema table, and research disclaimer.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

# 18-feature XGBoost model schema matching models/xgboost_wildfire_app.pkl
FEATURE_SCHEMA_ROWS = [
    {"#": 1, "Feature": "PRECIPITATION", "Unit / Encoding": "inches (mm / 25.4)", "Importance (%)": 3.51, "Description": "Daily precipitation sum"},
    {"#": 2, "Feature": "MAX_TEMP", "Unit / Encoding": "°F (°C × 9/5 + 32)", "Importance (%)": 3.15, "Description": "Daily 2 m max air temperature"},
    {"#": 3, "Feature": "MIN_TEMP", "Unit / Encoding": "°F (°C × 9/5 + 32)", "Importance (%)": 2.40, "Description": "Daily 2 m min air temperature"},
    {"#": 4, "Feature": "AVG_WIND_SPEED", "Unit / Encoding": "mph (km/h × 0.6214)", "Importance (%)": 2.50, "Description": "Daily 10 m wind speed"},
    {"#": 5, "Feature": "DAY_OF_YEAR", "Unit / Encoding": "Integer (1–366)", "Importance (%)": 2.46, "Description": "Calendar day of year"},
    {"#": 6, "Feature": "MONTH", "Unit / Encoding": "Integer (1–12)", "Importance (%)": 2.14, "Description": "Calendar month"},
    {"#": 7, "Feature": "NDVI", "Unit / Encoding": "Scaled float (× 0.0001)", "Importance (%)": 2.58, "Description": "MODIS vegetation greenness (-0.2 to 1.0)"},
    {"#": 8, "Feature": "EVI", "Unit / Encoding": "Scaled float (× 0.0001)", "Importance (%)": 2.44, "Description": "MODIS enhanced vegetation index"},
    {"#": 9, "Feature": "LST_C", "Unit / Encoding": "°C (raw × 0.02 − 273.15)", "Importance (%)": 6.28, "Description": "MODIS land surface temperature in Celsius"},
    {"#": 10, "Feature": "fire_last_7", "Unit / Encoding": "Integer count (≥ 0)", "Importance (%)": 51.57, "Description": "FIRMS active fire detections within ~25 km (7d)"},
    {"#": 11, "Feature": "TEMP_RANGE", "Unit / Encoding": "°F (MAX_TEMP − MIN_TEMP)", "Importance (%)": 2.67, "Description": "Diurnal air temperature range"},
    {"#": 12, "Feature": "SEASON", "Unit / Encoding": "Integer (0–3)", "Importance (%)": 2.41, "Description": "0: Winter, 1: Spring, 2: Summer, 3: Fall"},
    {"#": 13, "Feature": "dryness", "Unit / Encoding": "Float index", "Importance (%)": 2.52, "Description": "(MAX_TEMP − PRECIPITATION) / (PRECIPITATION + 1)"},
    {"#": 14, "Feature": "roll_precip_7", "Unit / Encoding": "inches", "Importance (%)": 3.14, "Description": "7-day chronological rolling mean precipitation"},
    {"#": 15, "Feature": "roll_wind_7", "Unit / Encoding": "mph", "Importance (%)": 2.61, "Description": "7-day chronological rolling mean wind speed"},
    {"#": 16, "Feature": "roll_temp_range_7", "Unit / Encoding": "°F", "Importance (%)": 2.56, "Description": "7-day chronological rolling mean temp range"},
    {"#": 17, "Feature": "roll_ndvi_3", "Unit / Encoding": "Scaled float", "Importance (%)": 2.46, "Description": "3-day chronological rolling mean NDVI"},
    {"#": 18, "Feature": "roll_evi_3", "Unit / Encoding": "Scaled float", "Importance (%)": 2.61, "Description": "3-day chronological rolling mean EVI"},
]

st.title(":material/menu_book: How it works & model guide", anchor=False)
st.caption(
    "End-to-end live data architecture, unit conversion pipeline, 18-feature XGBoost model, and SHAP explainability."
)

# End-to-end architecture SVG diagram
st.subheader(":material/account_tree: Live prediction architecture", anchor=False)
with st.container(border=True):
    st.image(
        "assets/architecture.svg",
        width="stretch",
        alt=(
            "End-to-end architecture diagram showing Open-Meteo, MODIS Google Earth Engine, "
            "and NASA FIRMS feeding live unit conversion and 18-feature engineering into "
            "the XGBoost classifier and SHAP TreeExplainer dashboard outputs"
        ),
    )

# 4-step live pipeline walkthrough
st.subheader(":material/bolt: Step-by-step live execution", anchor=False)
s1, s2 = st.columns(2, gap="medium")
with s1:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/cloud_download: 1. Live data fetching (cached 1 hr)**")
        st.markdown(
            "- **Open-Meteo (`/v1/forecast`):** Pulls `past_days=7` + `forecast_days=3` "
            "in `America/Los_Angeles` timezone.\n"
            "- **MODIS via Earth Engine (`5 km` buffer):** Queries recent `MOD13Q1` (NDVI/EVI) "
            "and `MOD11A1` (daytime LST) mosaics to stay cloud-robust.\n"
            "- **NASA FIRMS (`25 km` buffer):** Counts active `T21` thermal fire detections "
            "over the past 7 days."
        )
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/calculate: 3. Stateless 10-day rolling features**")
        st.markdown(
            "All 10 daily rows are sorted chronologically and deduplicated by `DATE` in memory "
            "(zero CSV mutation). The pipeline then derives `TEMP_RANGE`, `SEASON`, `dryness`, "
            "7-day rolling weather means (`roll_precip_7`, `roll_wind_7`, `roll_temp_range_7`), "
            "and 3-day rolling vegetation means (`roll_ndvi_3`, `roll_evi_3`)."
        )
with s2:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/swap_horiz: 2. Live unit conversion**")
        st.markdown(
            "The pre-trained XGBoost model expects exact training units:\n"
            "- Air temperatures converted `°C → °F` (`°C × 9/5 + 32`)\n"
            "- Precipitation converted `mm → inches` (`mm / 25.4`)\n"
            "- Wind speed converted `km/h → mph` (`km/h × 0.621371`)\n"
            "- MODIS `LST_C` kept in **°C** (`raw × 0.02 − 273.15`, with °F → °C air-temp fallback)."
        )
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/psychology: 4. XGBoost inference & SHAP**")
        st.markdown(
            "- **Probability (`PROB`):** Batch-scored across all 10 days by `XGBClassifier`.\n"
            "- **Risk bands:** **Low** (`< 25%`), **Moderate** (`25–50%`), **High** (`≥ 50%`).\n"
            "- **Confidence:** Decision margin `|PROB − 0.5| × 2 × 100%` (distance from 50%).\n"
            "- **SHAP drivers:** Exact `shap.TreeExplainer` log-odds attributions on the peak day."
        )

# Compact 18-feature XGBoost schema table with explicit scroll height & column tooltips
st.subheader(
    ":material/table_chart: 18-feature XGBoost schema",
    anchor=False,
    help="Exact 18-column input schema and relative feature importances for models/xgboost_wildfire_app.pkl.",
)
st.caption("Scroll inside the table below to inspect all 18 model features in exact training order.")
st.dataframe(
    pd.DataFrame(FEATURE_SCHEMA_ROWS),
    hide_index=True,
    width="stretch",
    height=360,
    column_config={
        "#": st.column_config.NumberColumn("#", format="%d"),
        "Feature": st.column_config.TextColumn("Feature", help="Exact column name expected by XGBoost."),
        "Unit / Encoding": st.column_config.TextColumn("Unit / Encoding", help="Required unit or numeric encoding."),
        "Importance (%)": st.column_config.NumberColumn(
            "Importance (%)", format="%.2f%%", help="Relative XGBoost gain importance from model training."
        ),
        "Description": st.column_config.TextColumn("Description"),
    },
    alt="Table of all 18 XGBoost input features, expected units, feature importances, and descriptions",
)

# Research disclaimer
st.info(
    "Predictions are statistical approximations built for research and educational exploration, "
    "not official emergency fire alerts. Always follow CAL FIRE and local emergency agencies.",
    title="Research disclaimer",
    icon=":material/info:",
)
