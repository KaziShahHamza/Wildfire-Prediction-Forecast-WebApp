"""
California Wildfire Forecast — WUI location presets, risk bands, and map builder.

Defines the five curated California Wildland-Urban Interface (WUI) monitoring
presets, California geographic bounding box constraints, risk-band
classification (`Low`, `Moderate`, `High`), and PyDeck map-deck construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pydeck as pdk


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

# Default presets selected on initial page load
DEFAULT_PRESET_NAMES: list[str] = [
    "LA Foothills / Angeles NF",
    "Napa / Sonoma Foothills",
]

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
        }
    if prob < 0.50:
        return {
            "level": "Moderate",
            "badge_color": "orange",
            "rgba": [217, 119, 6, 225],
        }
    return {
        "level": "High",
        "badge_color": "red",
        "rgba": [220, 38, 38, 235],
    }


# Build the PyDeck scatterplot overview deck for selected monitoring points
def build_risk_map_deck(map_df: pd.DataFrame) -> pdk.Deck:
    """Build an interactive PyDeck scatterplot map of California monitoring points."""
    center_lat = float(map_df["lat"].mean()) if not map_df.empty else 37.2
    center_lon = float(map_df["lon"].mean()) if not map_df.empty else -120.5
    zoom = 5.3 if len(map_df) > 1 else 8.0

    layer = pdk.Layer(
        "ScatterplotLayer",
        id="wildfire-risk-points",
        data=map_df,
        get_position=["lon", "lat"],
        get_fill_color="color",
        get_line_color=[255, 255, 255, 220],
        get_radius="radius",
        radius_min_pixels=10,
        radius_max_pixels=36,
        line_width_min_pixels=2,
        stroked=True,
        filled=True,
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom,
        pitch=0,
    )

    return pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_style=None,
        tooltip={
            "html": (
                "<b>{name}</b><br/>"
                "Peak 3-day probability: <b>{prob_pct}%</b> ({risk_level})<br/>"
                "7-day active fires: {fire_last_7} | NDVI: {ndvi} | LST: {lst_c} °C"
            ),
            "style": {"backgroundColor": "#1f2937", "color": "#f9fafb"},
        },
    )
