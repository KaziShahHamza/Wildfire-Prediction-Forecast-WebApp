"""
California Wildfire Forecast — Page 1: Live Forecast & Map.

Displays the top-level KPI summary strip, the full-width dynamic PyDeck
California risk map (with 25 km FIRMS and 5 km MODIS geographic buffers),
and the compact sortable 3-day regional risk summary table.
"""

from __future__ import annotations

import streamlit as st

from services.scoring import score_locations
from ui.map_view import render_dynamic_map
from ui.region_card import render_kpi_strip, render_summary_table

# Page header and concise overview caption
st.title("California wildfire 3-day forecast", anchor=False)
st.caption(
    "Live 3-day wildfire risk overview combining Open-Meteo 10-day weather, "
    "MODIS satellite vegetation & land surface temperature, and 7-day FIRMS active fires."
)

# Read active monitoring locations selected in the shared sidebar
active_locations = st.session_state.get("active_locations", [])
if not active_locations:
    st.info(
        "Select at least one California area in the sidebar or add custom coordinates.",
        icon=":material/info:",
    )
    st.stop()

# Layout-first skeleton holds the KPI strip slot while cached/live loaders run
with st.skeleton(height=110):
    location_results = score_locations(active_locations)
    render_kpi_strip(location_results)

# Dynamic full-width California risk map (25 km FIRMS + 5 km MODIS buffers)
render_dynamic_map(location_results)

# Compact sortable 3-day regional risk summary table
render_summary_table(location_results)
