"""
California Wildfire Forecast — dynamic interactive risk map section.

Renders the full-width California PyDeck risk map with true geographic buffer
rings (25 km FIRMS fire detection zone + 5 km MODIS sampling buffer + center
pin) and interactive controls to focus/zoom on a specific region, switch
between Peak / Day 1 / Day 2 / Day 3 forecast horizons, and toggle buffer layers.
"""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd
import streamlit as st

from services.locations import (
    FIRMS_BUFFER_METERS,
    MODIS_RING_METERS,
    build_risk_map_deck,
    classify_risk,
)

# Horizon and buffer-zone filter options exposed in the map toolbar
MAP_HORIZON_OPTIONS = ["Peak", "Day 1", "Day 2", "Day 3"]
MAP_BUFFER_OPTIONS = ["25 km FIRMS", "5 km MODIS"]


# Build the PyDeck DataFrame for a chosen forecast horizon (Peak or Day 1..3)
def build_map_dataframe(
    location_results: Sequence[dict[str, Any]],
    horizon: str = "Peak",
) -> pd.DataFrame:
    """Create a map-ready DataFrame for the selected forecast horizon."""
    rows: list[dict[str, Any]] = []
    day_index_map = {"Day 1": 0, "Day 2": 1, "Day 3": 2}

    for res in location_results:
        loc = res["location"]
        forecast_df = res["forecast_df"]
        fire_count = int(res["fire_info"]["count"])

        # Pick either the peak-risk forecast day or a specific Day 1..3 row
        if horizon in day_index_map and len(forecast_df) > day_index_map[horizon]:
            row = forecast_df.iloc[day_index_map[horizon]]
            horizon_label = f"{horizon} · {row['DATE']}"
        else:
            peak_idx = int(forecast_df["PROB"].idxmax()) if not forecast_df.empty else 0
            row = forecast_df.iloc[peak_idx] if not forecast_df.empty else res["ts_df"].iloc[-1]
            horizon_label = f"Peak · {row['DATE']}"

        prob = float(row["PROB"])
        risk = classify_risk(prob)

        rows.append(
            {
                "name": loc.name,
                "lat": loc.lat,
                "lon": loc.lon,
                "prob_pct": round(prob * 100.0, 1),
                "risk_level": risk["level"],
                "horizon_label": horizon_label,
                "color": risk["rgba"],
                "outer_color": risk["outer_rgba"],
                "inner_color": risk["inner_rgba"],
                "line_color": risk["line_rgba"],
                "firms_radius": FIRMS_BUFFER_METERS,
                "modis_radius": MODIS_RING_METERS,
                "fire_last_7": fire_count,
                "ndvi": round(float(row["NDVI"]), 2),
                "lst_c": round(float(row["LST_C"]), 1),
            }
        )

    return pd.DataFrame(rows)


# Render the interactive California risk map card with focus, horizon, and layer controls
def render_dynamic_map(location_results: Sequence[dict[str, Any]]) -> None:
    """Render the dynamic California wildfire risk map and its interactive toolbar."""
    region_names = [res["location"].name for res in location_results]
    focus_options = ["All California", *region_names]

    with st.container(border=True):
        st.subheader(
            ":material/public: California wildfire risk map",
            anchor=False,
            help=(
                "Interactive PyDeck map displaying true-to-scale 25 km FIRMS active-fire "
                "buffers and 5 km MODIS satellite sampling rings for each monitored area."
            ),
        )

        # Interactive map toolbar: region focus, forecast horizon, and inline buffer filter
        c_focus, c_horizon, c_layers = st.columns([2.0, 2.0, 1.8], vertical_alignment="bottom")

        # Reset stored focus if a previously focused region was deselected
        if (
            "map_focus_region" in st.session_state
            and st.session_state.map_focus_region not in focus_options
        ):
            st.session_state.map_focus_region = "All California"

        focus_region = c_focus.selectbox(
            "Focus region",
            options=focus_options,
            key="map_focus_region",
            help="Center and zoom the map onto a specific California area or view the entire state.",
        )
        horizon = c_horizon.segmented_control(
            "Forecast horizon",
            options=MAP_HORIZON_OPTIONS,
            default="Peak",
            key="map_day_horizon",
            help="Switch map colors and tooltips between the 3-day peak risk or Day 1, Day 2, and Day 3.",
        )
        selected_horizon = horizon or "Peak"

        # Inline multi-select pills for toggling 25 km FIRMS and 5 km MODIS buffers
        selected_buffers = c_layers.pills(
            "Buffer zones",
            options=MAP_BUFFER_OPTIONS,
            default=MAP_BUFFER_OPTIONS,
            selection_mode="multi",
            key="map_buffer_layers",
            help="Show or hide the 25 km FIRMS fire-detection ring and 5 km MODIS satellite ring.",
        )
        active_buffers = set(selected_buffers or [])
        show_firms = "25 km FIRMS" in active_buffers
        show_modis = "5 km MODIS" in active_buffers

        # Build horizon-specific DataFrame and render unclamped geographic buffers
        map_df = build_map_dataframe(location_results, horizon=selected_horizon)
        deck = build_risk_map_deck(
            map_df,
            focus_location=focus_region,
            show_firms_buffer=show_firms,
            show_modis_buffer=show_modis,
        )

        st.pydeck_chart(
            deck,
            height=400,
            key="california_risk_map",
            alt=(
                f"Interactive California wildfire risk map showing {len(map_df)} monitoring "
                f"regions for {selected_horizon} forecast with 25 km FIRMS and 5 km MODIS buffers"
            ),
        )
        st.caption(
            "Outer ring: 25 km FIRMS active-fire search zone · Inner ring: 5 km MODIS sampling buffer · "
            "Risk bands: Low (<25%), Moderate (25–50%), High (≥50%)."
        )
