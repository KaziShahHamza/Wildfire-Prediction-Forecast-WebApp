"""
California Wildfire Forecast — Page 1: Live Forecast & Map.

Displays the live California local clock and statewide weather snapshot,
the top-level KPI summary strip, the full-width dynamic PyDeck California
risk map (25 km FIRMS and 5 km MODIS geographic buffers), and the compact
sortable 3-day regional risk summary table.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from services.scoring import score_locations
from ui.map_view import render_dynamic_map
from ui.region_card import render_kpi_strip, render_summary_table

# Current California local timestamp (PST/PDT) for live forecast context
ca_now = datetime.now(ZoneInfo("America/Los_Angeles"))
ca_clock = ca_now.strftime("%A, %b %d, %Y · %I:%M %p %Z")

# Page header and prominent California local time banner
st.title(":material/local_fire_department: California wildfire 3-day forecast", anchor=False)

# Read active monitoring locations selected in the shared sidebar
active_locations = st.session_state.get("active_locations", [])
if not active_locations:
    st.info(
        "Select at least one California area in the sidebar or add custom coordinates.",
        icon=":material/info:",
    )
    st.stop()

# Layout-first skeleton holds the live clock, weather strip, and KPI strip
with st.skeleton(height=180):
    location_results = score_locations(active_locations)
    # Compute today's statewide weather snapshot across active monitoring areas
    today_rows = [
        r["forecast_df"].iloc[0] if not r["forecast_df"].empty else r["ts_df"].iloc[-1]
        for r in location_results
    ]
    avg_max = sum(float(row["MAX_TEMP"]) for row in today_rows) / len(today_rows)
    avg_min = sum(float(row["MIN_TEMP"]) for row in today_rows) / len(today_rows)
    avg_wind = sum(float(row["AVG_WIND_SPEED"]) for row in today_rows) / len(today_rows)
    max_precip = max(float(row["PRECIPITATION"]) for row in today_rows)
    with st.container(border=True):
        st.markdown(f"#### :material/schedule: California local time: **{ca_clock}**")
        st.markdown(
            f"##### :material/thermostat: **Today's CA avg:** {avg_max:.0f}°F / {avg_min:.0f}°F · "
            f":material/air: **Wind:** {avg_wind:.1f} mph · "
            f":material/water_drop: **Peak precip:** {max_precip:.2f} in · "
            ":material/satellite_alt: **Live feeds:** Open-Meteo, NASA MODIS, NASA FIRMS"
        )
    render_kpi_strip(location_results)

# Dynamic full-width California risk map (25 km FIRMS + 5 km MODIS buffers)
render_dynamic_map(location_results)

# Compact sortable 3-day regional risk summary table
render_summary_table(location_results)
