"""
California Wildfire Forecast — WUI location presets, risk bands, and map builder.

Defines the five curated California Wildland-Urban Interface (WUI) monitoring
presets (all 5 loaded by default), California geographic bounding constraints,
risk-band classification (`Low`, `Moderate`, `High`), and a dynamic multi-layer
PyDeck map builder using true meter-scale geographic buffers (25 km FIRMS ring,
5 km MODIS ring, and center anchor pin) without pixel-cap shrinking on zoom.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pydeck as pdk

# Geographic buffer radii in true meters matching backend data queries
FIRMS_BUFFER_METERS = 25000  # ~25 km FIRMS active-fire search zone
MODIS_RING_METERS = 5000     # 5 km MODIS satellite sampling buffer


# Immutable metadata record for a California monitoring point
@dataclass(frozen=True)
class Location:
    """Named California geographic monitoring point."""

    name: str
    lat: float
    lon: float
    region: str
    description: str


# Curated California WUI presets with representative wildland vegetation cover
CALIFORNIA_WUI_PRESETS: dict[str, Location] = {
    "LA Foothills / Angeles NF": Location(
        name="LA Foothills / Angeles NF",
        lat=34.22,
        lon=-118.17,
        region="Southern California",
        description="San Gabriel Mountain foothills bordering Altadena and La Cañada Flintridge.",
    ),
    "Napa / Sonoma Foothills": Location(
        name="Napa / Sonoma Foothills",
        lat=38.50,
        lon=-122.47,
        region="North Bay",
        description="Mayacamas and Napa Valley wildland-urban interface.",
    ),
    "Santa Barbara Foothills": Location(
        name="Santa Barbara Foothills",
        lat=34.46,
        lon=-119.71,
        region="Central Coast",
        description="Santa Ynez Mountain front country above Santa Barbara.",
    ),
    "Shasta / Redding WUI": Location(
        name="Shasta / Redding WUI",
        lat=40.63,
        lon=-122.49,
        region="Northern California",
        description="Whiskeytown–Shasta–Trinity foothills west of Redding.",
    ),
    "East Bay Hills (Oakland/Berkeley)": Location(
        name="East Bay Hills (Oakland/Berkeley)",
        lat=37.88,
        lon=-122.22,
        region="San Francisco Bay Area",
        description="Diablo winds corridor along the Berkeley and Oakland hills.",
    ),
}

# Load all 5 California WUI regions by default on initial app startup
DEFAULT_PRESET_NAMES: list[str] = list(CALIFORNIA_WUI_PRESETS.keys())

# Valid California latitude/longitude bounds for custom coordinate inputs
CA_LAT_BOUNDS = (32.5, 42.1)
CA_LON_BOUNDS = (-124.5, -114.0)


# Classify a 0–1 wildfire probability into risk label, badge color, and map RGBA
def classify_risk(prob: float) -> dict[str, Any]:
    """Classify wildfire probability (0–1) into a risk band, badge color, and map RGBA."""
    if prob < 0.25:
        return {
            "level": "Low",
            "badge_color": "green",
            "rgba": [22, 163, 74, 210],
            "outer_rgba": [22, 163, 74, 48],
            "inner_rgba": [22, 163, 74, 105],
            "line_rgba": [21, 128, 61, 210],
        }
    if prob < 0.50:
        return {
            "level": "Moderate",
            "badge_color": "orange",
            "rgba": [217, 119, 6, 225],
            "outer_rgba": [217, 119, 6, 56],
            "inner_rgba": [217, 119, 6, 120],
            "line_rgba": [180, 83, 9, 220],
        }
    return {
        "level": "High",
        "badge_color": "red",
        "rgba": [220, 38, 38, 235],
        "outer_rgba": [220, 38, 38, 64],
        "inner_rgba": [220, 38, 38, 135],
        "line_rgba": [185, 28, 28, 230],
    }


# Build the dynamic multi-layer PyDeck map with true geographic meter buffers
def build_risk_map_deck(
    map_df: pd.DataFrame,
    *,
    focus_location: str | None = None,
    show_firms_buffer: bool = True,
    show_modis_buffer: bool = True,
) -> pdk.Deck:
    """Build an interactive PyDeck map with true-to-scale 25 km and 5 km buffers."""
    df = map_df.copy()

    # Backfill optional multi-layer columns if called with a legacy DataFrame
    if "outer_color" not in df.columns:
        df["outer_color"] = df["color"].apply(lambda c: [c[0], c[1], c[2], 50])
    if "inner_color" not in df.columns:
        df["inner_color"] = df["color"].apply(lambda c: [c[0], c[1], c[2], 115])
    if "line_color" not in df.columns:
        df["line_color"] = df["color"]
    if "horizon_label" not in df.columns:
        df["horizon_label"] = "Peak 3-day"
    if "firms_radius" not in df.columns:
        df["firms_radius"] = FIRMS_BUFFER_METERS
    if "modis_radius" not in df.columns:
        df["modis_radius"] = MODIS_RING_METERS

    # Determine camera center and zoom from focus selection
    focused = (
        df[df["name"] == focus_location]
        if focus_location and focus_location != "All California" and not df.empty
        else pd.DataFrame()
    )
    if not focused.empty:
        center_lat = float(focused.iloc[0]["lat"])
        center_lon = float(focused.iloc[0]["lon"])
        zoom = 9.5
    else:
        center_lat = float(df["lat"].mean()) if not df.empty else 37.2
        center_lon = float(df["lon"].mean()) if not df.empty else -120.5
        zoom = 5.3 if len(df) > 1 else 8.5

    layers: list[pdk.Layer] = []

    # Layer 1: 25 km FIRMS active-fire search buffer (unclamped meter radius)
    if show_firms_buffer:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="firms-25km-buffer",
                data=df,
                get_position=["lon", "lat"],
                get_fill_color="outer_color",
                get_line_color="line_color",
                get_radius="firms_radius",
                radius_units="meters",
                radius_min_pixels=12,
                line_width_min_pixels=1.5,
                stroked=True,
                filled=True,
                pickable=True,
            )
        )

    # Layer 2: 5 km MODIS vegetation & LST sampling buffer (unclamped meter radius)
    if show_modis_buffer:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="modis-5km-buffer",
                data=df,
                get_position=["lon", "lat"],
                get_fill_color="inner_color",
                get_line_color="line_color",
                get_radius="modis_radius",
                radius_units="meters",
                radius_min_pixels=7,
                line_width_min_pixels=1.5,
                stroked=True,
                filled=True,
                pickable=True,
            )
        )

    # Layer 3: Crisp center anchor pin visible at every zoom level
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            id="wildfire-center-pins",
            data=df,
            get_position=["lon", "lat"],
            get_fill_color="color",
            get_line_color=[255, 255, 255, 235],
            get_radius=600,
            radius_units="meters",
            radius_min_pixels=5,
            radius_max_pixels=9,
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=True,
        )
    )

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom,
        pitch=0,
    )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style=None,
        tooltip={
            "html": (
                "<b>{name}</b> ({horizon_label})<br/>"
                "Wildfire probability: <b>{prob_pct}%</b> ({risk_level})<br/>"
                "7-day active fires (25 km): {fire_last_7}<br/>"
                "MODIS (5 km): NDVI {ndvi} | LST {lst_c} °C"
            ),
            "style": {"backgroundColor": "#1f2937", "color": "#f9fafb"},
        },
    )
