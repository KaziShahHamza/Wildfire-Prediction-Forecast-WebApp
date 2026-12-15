"""
California Wildfire 3-Day Forecast — Streamlit dashboard entrypoint.

Orchestrates the sidebar location controls (`ui.sidebar`), cached weather /
MODIS / FIRMS data loading and XGBoost + SHAP scoring, layout-first skeleton
loading, the dynamic California geographic risk map (`ui.map_view`), and
per-region forecast cards (`ui.region_card`).
"""

from __future__ import annotations

from typing import Any, Sequence

import streamlit as st

from services.explain import explain_prediction
from services.features import build_feature_timeseries
from services.fire import fetch_fire_activity
from services.locations import Location, classify_risk
from services.model import predict_fire_series
from services.modis import fetch_modis
from services.weather import fetch_weather_forecast
from ui.map_view import render_dynamic_map
from ui.region_card import (
    decision_margin,
    fmt_pct,
    render_kpi_strip,
    render_region_card,
)
from ui.sidebar import render_sidebar


# Fetch data, engineer 18 features, score probabilities, and compute SHAP per region
def score_locations(locations: Sequence[Location]) -> list[dict[str, Any]]:
    """Run the cached weather/MODIS/FIRMS + XGBoost + SHAP pipeline for each location."""
    results: list[dict[str, Any]] = []
    for loc in locations:
        weather_days = fetch_weather_forecast(loc.lat, loc.lon, days=3, past_days=7)
        modis = fetch_modis(loc.lat, loc.lon)
        fire_info = fetch_fire_activity(loc.lat, loc.lon)
        fire_count = int(fire_info["count"])

        # Build stateless 10-day feature series and score all days in one batch
        ts_df = build_feature_timeseries(weather_days, modis=modis, fire_last_7=fire_count)
        ts_df["PROB"] = predict_fire_series(ts_df)
        ts_df["PROB_PERCENT"] = ts_df["PROB"].apply(lambda x: fmt_pct(x, 1))
        ts_df["MARGIN"] = ts_df["PROB"].apply(decision_margin)
        ts_df["MARGIN_PERCENT"] = ts_df["MARGIN"].apply(lambda x: fmt_pct(x, 1))

        # Identify peak risk within the 3-day forecast window for map + SHAP focus
        forecast_df = ts_df[ts_df["PERIOD"] == "Forecast"].reset_index(drop=True)
        peak_idx = int(forecast_df["PROB"].idxmax()) if not forecast_df.empty else 0
        peak_row = forecast_df.iloc[peak_idx] if not forecast_df.empty else ts_df.iloc[-1]
        peak_prob = float(peak_row["PROB"])

        results.append(
            {
                "location": loc,
                "ts_df": ts_df,
                "forecast_df": forecast_df,
                "modis": modis,
                "fire_info": fire_info,
                "peak_prob": peak_prob,
                "peak_date": str(peak_row["DATE"]),
                "risk": classify_risk(peak_prob),
                "shap_info": explain_prediction(peak_row.to_dict(), top_n=8),
            }
        )
    return results


# Configure page metadata once at top of script
st.set_page_config(
    page_title="California wildfire 3-day forecast",
    page_icon=":material/local_fire_department:",
    layout="wide",
)

# Initialize session state for optional user-defined coordinates
if "custom_location" not in st.session_state:
    st.session_state.custom_location = None

# Render fast static chrome and sidebar controls before any data fetches
active_locations = render_sidebar()

st.title("California wildfire 3-day forecast", anchor=False)
st.caption(
    "Wildland-urban interface (WUI) risk estimates combining Open-Meteo 10-day weather, "
    "MODIS satellite vegetation & land surface temperature, and 7-day FIRMS active fires."
)

if not active_locations:
    st.info(
        "Select at least one California WUI preset in the sidebar or add custom coordinates.",
        icon=":material/info:",
    )
    st.stop()

# Layout-first skeleton holds the KPI strip slot while cached/live loaders run
with st.skeleton(height=110):
    location_results = score_locations(active_locations)
    render_kpi_strip(location_results)

# Dynamic full-width California risk map (25 km FIRMS + 5 km MODIS buffers)
render_dynamic_map(location_results)

# Per-region forecast cards arranged in a clean 2-column grid
st.subheader("Regional 3-day forecasts & SHAP drivers", anchor=False)
cols = st.columns(min(len(location_results), 2))
for idx, result in enumerate(location_results):
    with cols[idx % len(cols)]:
        render_region_card(result, idx=idx)
