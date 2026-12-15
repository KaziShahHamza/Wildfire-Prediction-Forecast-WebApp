"""
California Wildfire 3-Day Forecast — multipage Streamlit entrypoint.

Configures wide layout, registers the 3-page `st.navigation` router
(`Live Forecast & Map`, `Regional Deep-Dive`, and `How It Works & Model Guide`),
renders the shared sidebar location controls, and dispatches to the active page.
"""

from __future__ import annotations

import streamlit as st

from ui.sidebar import render_sidebar

# Configure shared layout without a global page_title so each st.Page sets its own
st.set_page_config(
    page_icon=":material/local_fire_department:",
    layout="wide",
)

# Display the app wordmark at the top of the sidebar above navigation links
st.logo("assets/logo.svg", size="large")
st.html(
    "<style>[data-testid='stSidebarHeader'] img { height: 3.4rem !important; "
    "max-height: 3.4rem !important; width: auto !important; }</style>"
)

# Initialize session state for optional user-defined coordinates
if "custom_location" not in st.session_state:
    st.session_state.custom_location = None

# Define the 3 multipage routes with per-page titles and Material icons
pages = [
    st.Page(
        "app_pages/forecast_map.py",
        title="Live Forecast & Map",
        icon=":material/map:",
        default=True,
    ),
    st.Page(
        "app_pages/regional_deep_dive.py",
        title="Regional Deep-Dive",
        icon=":material/analytics:",
    ),
    st.Page(
        "app_pages/methodology.py",
        title="How It Works & Model Guide",
        icon=":material/menu_book:",
    ),
]

# Render navigation and shared sidebar location controls before running the page
pg = st.navigation(pages)
st.session_state["active_locations"] = render_sidebar()
pg.run()
