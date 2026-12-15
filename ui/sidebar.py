"""
California Wildfire Forecast — shared sidebar monitoring controls.

Renders the left sidebar containing the 5 California area preset pills
(all selected by default), the custom California coordinate submission form,
and active custom-point management shared across all multipage views.
"""

from __future__ import annotations

import streamlit as st

from services.locations import (
    CA_LAT_BOUNDS,
    CA_LON_BOUNDS,
    CALIFORNIA_WUI_PRESETS,
    DEFAULT_PRESET_NAMES,
    Location,
)


# Render sidebar controls and return the ordered list of active California locations
def render_sidebar() -> list[Location]:
    """Render sidebar location controls and return all active monitoring points."""
    with st.sidebar:
        st.subheader(":material/tune: Monitoring controls", anchor=False)
        st.caption("Select California wildland-urban interface (WUI) zones or add a custom point.")

        # Multi-select pills defaulting to all 5 California WUI regions
        selected_names = st.pills(
            "California WUI presets",
            options=list(CALIFORNIA_WUI_PRESETS.keys()),
            default=DEFAULT_PRESET_NAMES,
            selection_mode="multi",
            key="wui_presets",
            help="Toggle any of the 5 curated California wildland-urban interface monitoring areas.",
        )

        # Collapsible form to add one custom California coordinate point
        with st.expander("Add custom coordinates", icon=":material/add_location_alt:"):
            with st.form("custom_location_form", border=False):
                custom_name = st.text_input(
                    "Location label",
                    value="Custom CA point",
                    max_chars=48,
                    key="custom_name_input",
                )
                custom_lat = st.number_input(
                    "Latitude (°N)",
                    min_value=CA_LAT_BOUNDS[0],
                    max_value=CA_LAT_BOUNDS[1],
                    value=36.75,
                    step=0.05,
                    format="%.4f",
                    key="custom_lat_input",
                )
                custom_lon = st.number_input(
                    "Longitude (°E)",
                    min_value=CA_LON_BOUNDS[0],
                    max_value=CA_LON_BOUNDS[1],
                    value=-119.77,
                    step=0.05,
                    format="%.4f",
                    key="custom_lon_input",
                )
                submitted = st.form_submit_button("Add point", width="stretch")

            if submitted:
                label = custom_name.strip() or f"Custom ({custom_lat:.2f}, {custom_lon:.2f})"
                st.session_state.custom_location = Location(
                    name=label,
                    lat=float(custom_lat),
                    lon=float(custom_lon),
                    region="Custom",
                    description=f"User-defined coordinates ({custom_lat:.4f}, {custom_lon:.4f}).",
                )

            # Display active custom point with a one-click removal button
            if st.session_state.custom_location is not None:
                loc = st.session_state.custom_location
                st.caption(f"Active custom point: **{loc.name}** ({loc.lat:.4f}, {loc.lon:.4f})")
                if st.button("Remove custom point", key="clear_custom_loc", width="stretch"):
                    st.session_state.custom_location = None
                    st.rerun()

    # Combine selected WUI presets with the optional custom location
    active_locations: list[Location] = [
        CALIFORNIA_WUI_PRESETS[name] for name in (selected_names or [])
    ]
    if st.session_state.custom_location is not None:
        active_locations.append(st.session_state.custom_location)

    return active_locations
