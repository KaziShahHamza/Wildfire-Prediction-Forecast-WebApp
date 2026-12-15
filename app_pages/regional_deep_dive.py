"""
California Wildfire Forecast — Page 2: Regional Deep-Dive.

Renders full-width stacked region cards for each selected California area,
pairing the 10-day wildfire probability trend side-by-side with top SHAP
feature drivers and an always-visible 10-day environmental features table.
"""

from __future__ import annotations

import streamlit as st

from services.scoring import score_locations
from ui.region_card import render_region_card

# Page header and concise overview caption
st.title("Regional deep-dive", anchor=False)
st.caption(
    "Full-width 10-day probability trends, peak-day SHAP risk drivers, and daily "
    "environmental features for each selected California area."
)

# Read active monitoring locations selected in the shared sidebar
active_locations = st.session_state.get("active_locations", [])
if not active_locations:
    st.info(
        "Select at least one California area in the sidebar or add custom coordinates.",
        icon=":material/info:",
    )
    st.stop()

# Score active locations inside a skeleton slot, then stack full-width cards
with st.skeleton(height=160):
    location_results = score_locations(active_locations)

for idx, result in enumerate(location_results):
    render_region_card(result, idx=idx)
