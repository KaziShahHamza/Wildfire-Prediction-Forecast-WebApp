"""
California Wildfire Forecast — Page 3: How It Works & Model Guide.

Explains the 18-feature XGBoost schema and units, the Open-Meteo / MODIS /
FIRMS data pipeline, wildfire risk bands, decision margin formula, SHAP
TreeExplainer attribution, and research disclaimer.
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

st.title("How it works & model guide", anchor=False)
st.caption(
    "Data sources, 18-feature XGBoost pipeline, risk classification bands, and SHAP explainability."
)

# Data pipeline overview in 3 balanced cards
st.subheader("Live data pipeline", anchor=False)
col_weather, col_modis, col_firms = st.columns(3, gap="medium")
with col_weather:
    with st.container(border=True, height="stretch"):
        st.markdown("**Open-Meteo weather**")
        st.markdown(
            "Fetches a stateless 10-day daily series (`past_days=7` + `forecast_days=3`, "
            "`America/Los_Angeles`) for temperature, precipitation, and wind speed, then "
            "computes 3-day and 7-day chronological rolling means."
        )
with col_modis:
    with st.container(border=True, height="stretch"):
        st.markdown("**MODIS satellite (5 km buffer)**")
        st.markdown(
            "Queries Google Earth Engine `MOD13Q1` (NDVI/EVI) and `MOD11A1` (daytime LST in °C) "
            "over a 5 km buffered mosaic to stay resilient to single-pixel cloud cover."
        )
with col_firms:
    with st.container(border=True, height="stretch"):
        st.markdown("**NASA FIRMS active fires (25 km)**")
        st.markdown(
            "Counts active fire detections (`T21`) within a ~25 km radius over the past 7 days "
            "via Google Earth Engine `FIRMS` (or optional `FIRMS_MAP_KEY` REST override)."
        )

# Risk bands, decision margin, and SHAP explanation
st.subheader("Probability, risk bands, decision margin & SHAP", anchor=False)
left_col, right_col = st.columns(2, gap="medium")
with left_col:
    with st.container(border=True, height="stretch"):
        st.markdown("**Risk bands & decision margin**")
        st.markdown(
            "- **Low risk:** probability `< 25%`\n"
            "- **Moderate risk:** probability `25% – 50%`\n"
            "- **High risk:** probability `≥ 50%`\n"
            "- **Decision margin:** `|PROB − 0.5| × 2 × 100%` — measures how far the "
            "predicted probability sits from the 50% classification boundary."
        )
with right_col:
    with st.container(border=True, height="stretch"):
        st.markdown("**SHAP feature attribution**")
        st.markdown(
            "Each region's peak forecast day is explained with exact `shap.TreeExplainer` "
            "log-odds contributions. Positive values (red) push predicted wildfire risk higher; "
            "negative values (blue) push predicted risk lower relative to the model's base rate."
        )

# Full 18-feature model schema table
st.subheader("18-feature XGBoost schema", anchor=False)
st.dataframe(
    pd.DataFrame(FEATURE_SCHEMA_ROWS),
    hide_index=True,
    width="stretch",
    column_config={
        "#": st.column_config.NumberColumn("#", format="%d"),
        "Feature": st.column_config.TextColumn("Feature"),
        "Unit / Encoding": st.column_config.TextColumn("Unit / Encoding"),
        "Importance (%)": st.column_config.NumberColumn("Importance (%)", format="%.2f%%"),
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
