"""
California Wildfire Forecast — Page 2: Regional Deep-Dive.

Streams full-width stacked region cards progressively — each area loads inside
its own skeleton slot so the first area renders immediately while remaining
areas complete — pairing the 10-day probability trend side-by-side with top
SHAP risk drivers and a compact, expandable 10-day environmental features table.
"""

from __future__ import annotations

import streamlit as st

from services.scoring import score_single_location
from ui.loading import wildfire_loader
from ui.region_card import render_region_card

# Page header and concise overview caption
st.title(":material/analytics: Regional deep-dive", anchor=False)
st.caption(
    "Full-width 10-day probability trends, peak-day SHAP risk drivers, and daily "
    "environmental features streaming progressively for each selected California area."
)

# Read active monitoring locations selected in the shared sidebar
active_locations = st.session_state.get("active_locations", [])
if not active_locations:
    st.info(
        "Select at least one California area in the sidebar or add custom coordinates.",
        icon=":material/info:",
    )
    st.stop()

# Stream each area card progressively with an animated wildfire flame loader
for idx, loc in enumerate(active_locations):
    with wildfire_loader(f"Loading live weather & satellite feeds for {loc.name}..."):
        result = score_single_location(loc)
    render_region_card(result, idx=idx)
