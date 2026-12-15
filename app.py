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

# Display the app wordmark at the top of the sidebar and add subtle hover/motion polish
st.logo("assets/logo.svg", size="large")
st.html(
    """
    <style>
    [data-testid='stSidebarHeader'] {
        padding-top: 0.9rem !important;
        padding-bottom: 0.5rem !important;
    }
    [data-testid='stSidebarHeader'] img {
        height: 3.4rem !important;
        max-height: 3.4rem !important;
        width: auto !important;
        transition: transform 200ms ease;
    }
    [data-testid='stSidebarHeader'] img:hover {
        transform: scale(1.03);
    }
    [data-testid='stMetric'],
    [data-testid='stVerticalBlockBorderWrapper'],
    [class*='st-key-wx_box_'] {
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
    }
    [data-testid='stMetric']:hover,
    [data-testid='stVerticalBlockBorderWrapper']:hover,
    [class*='st-key-wx_box_']:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(180, 83, 9, 0.10);
        border-color: rgba(217, 119, 6, 0.50);
    }
    [data-testid='stSidebarNavLink'] {
        transition: transform 150ms ease, background-color 150ms ease;
    }
    [data-testid='stSidebarNavLink']:hover {
        transform: translateX(3px);
    }
    @keyframes fadeSlideIn {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: translateY(0); }
    }
    [data-testid='stMainBlockContainer'] {
        animation: fadeSlideIn 260ms ease-out;
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
    """
)

# Unroll Streamlit's inner scroll containers when ?capture=1 is set for full-page captures
if st.query_params.get("capture") == "1":
    st.html(
        """
        <style>
        html, body, #root, #root > div,
        .stApp, [data-testid='stApp'],
        [data-testid='stAppViewContainer'],
        [data-testid='stMain'],
        [data-testid='stMainBlockContainer'] {
            height: auto !important;
            min-height: 0 !important;
            max-height: none !important;
            overflow: visible !important;
            position: static !important;
        }
        [data-testid='stHeader'] {
            position: static !important;
        }
        </style>
        """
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
