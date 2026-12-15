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
from ui.loading import wildfire_loader
from ui.map_view import render_dynamic_map
from ui.region_card import render_kpi_strip, render_summary_table

# Current California local timestamp (PST/PDT) for live forecast context
ca_now = datetime.now(ZoneInfo("America/Los_Angeles"))
ca_date = ca_now.strftime("%a, %b %d, %Y")
ca_time = ca_now.strftime("%I:%M %p %Z")

# Page header
st.title(":material/local_fire_department: California wildfire 3-day forecast", anchor=False)

# Read active monitoring locations selected in the shared sidebar
active_locations = st.session_state.get("active_locations", [])
if not active_locations:
    st.info(
        "Select at least one California area in the sidebar or add custom coordinates.",
        icon=":material/info:",
    )
    st.stop()

# Animated wildfire flame loader while parallel loaders fetch live feeds
with wildfire_loader(
    f"Fetching live Open-Meteo, NASA MODIS & FIRMS feeds for {len(active_locations)} California areas..."
):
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

# Boxwise live California clock & statewide weather snapshot
w_cols = st.columns(4, gap="small")
weather_boxes = [
    (":material/schedule: California local time", ca_time, ca_date),
    (":material/thermostat: Today's CA avg temp", f"{avg_max:.0f}°F / {avg_min:.0f}°F", "High / Low"),
    (":material/air: Statewide avg wind", f"{avg_wind:.1f} mph", "10 m wind speed"),
    (":material/water_drop: Peak daily precip", f"{max_precip:.2f} in", "Open-Meteo forecast"),
]
for i, (col, (label, val, sub)) in enumerate(zip(w_cols, weather_boxes)):
    with col, st.container(border=True, height="stretch", key=f"wx_box_ca_{i}"):
        st.markdown(f":small[{label}]  \n**{val}**  \n:small[{sub}]")

render_kpi_strip(location_results)

# Dynamic full-width California risk map (25 km FIRMS + 5 km MODIS buffers)
render_dynamic_map(location_results)

# Compact sortable 3-day regional risk summary table
render_summary_table(location_results)
