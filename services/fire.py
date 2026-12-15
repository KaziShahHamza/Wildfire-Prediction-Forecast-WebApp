"""
California Wildfire Forecast — 7-day active fire detection service.

Computes `fire_last_7` (the dominant 51.57%-importance feature in the bundled
XGBoost model) by counting active fire detections within ~25 km (`0.25°`)
over the past 7 days. Queries Google Earth Engine's `FIRMS` (`T21`) collection
by default (zero extra API keys), with optional NASA FIRMS VIIRS REST API
override when `FIRMS_MAP_KEY` is configured.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import os
from typing import Any

import ee
import pandas as pd
import requests
import streamlit as st

from services.modis import init_earth_engine


# Read optional NASA FIRMS REST API key from Streamlit secrets or environment
def _get_firms_map_key() -> str:
    """Read optional NASA FIRMS MAP_KEY from Streamlit secrets or environment."""
    try:
        if "FIRMS_MAP_KEY" in st.secrets:
            val = str(st.secrets["FIRMS_MAP_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv("FIRMS_MAP_KEY", "").strip()


# Optional NASA FIRMS VIIRS bounding-box CSV endpoint (used when MAP_KEY is set)
def _fetch_nasa_firms_api(
    lat: float,
    lon: float,
    radius_deg: float,
    map_key: str,
) -> int:
    """Query NASA FIRMS bounding-box CSV endpoint for VIIRS active fires over 7 days."""
    west = round(lon - radius_deg, 4)
    south = round(lat - radius_deg, 4)
    east = round(lon + radius_deg, 4)
    north = round(lat + radius_deg, 4)
    url = (
        f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        f"{map_key}/VIIRS_SNPP_NRT/{west},{south},{east},{north}/7"
    )
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    text = resp.text.strip()
    if not text:
        return 0
    df = pd.read_csv(io.StringIO(text))
    if "latitude" not in df.columns or "longitude" not in df.columns:
        return 0
    return int(len(df))


# Default zero-key fire detector using Google Earth Engine's FIRMS T21 band
def _fetch_gee_firms(lat: float, lon: float, radius_deg: float) -> int:
    """Query Google Earth Engine FIRMS ImageCollection (T21) over the past 7 days."""
    init_earth_engine()

    # 8-day UTC window guarantees 7 full calendar days of daily FIRMS imagery
    end_dt = datetime.now(timezone.utc) + timedelta(days=1)
    start_dt = end_dt - timedelta(days=8)

    # Bounding box approximating ~25 km radius around (lat, lon)
    bbox = ee.Geometry.Rectangle(
        [lon - radius_deg, lat - radius_deg, lon + radius_deg, lat + radius_deg]
    )

    col = (
        ee.ImageCollection("FIRMS")
        .select("T21")
        .filterBounds(bbox)
        .filterDate(start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
    )

    # count() tallies valid (fire-detected) observations per 1 km pixel over 7 days
    fire_pixel_days = col.count()
    reduced = fire_pixel_days.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=bbox,
        scale=1000,
        bestEffort=True,
    ).get("T21")

    if reduced is None:
        return 0
    val = reduced.getInfo()
    return int(round(float(val))) if val is not None else 0


# Cached 7-day fire activity fetcher returning count + data source metadata
@st.cache_data(ttl=1800, max_entries=128, show_spinner=False)
def fetch_fire_activity(
    lat: float,
    lon: float,
    radius_deg: float = 0.25,
) -> dict[str, Any]:
    """Return 7-day active fire detection count and source metadata around ``(lat, lon)``."""
    map_key = _get_firms_map_key()
    if map_key:
        try:
            count = _fetch_nasa_firms_api(lat, lon, radius_deg, map_key)
            return {
                "count": count,
                "source": "NASA FIRMS API (VIIRS)",
                "status": "ok",
            }
        except Exception:
            # Fall through to GEE FIRMS if NASA REST API fails
            pass

    try:
        count = _fetch_gee_firms(lat, lon, radius_deg)
        return {
            "count": count,
            "source": "Google Earth Engine FIRMS",
            "status": "ok",
        }
    except Exception:
        return {
            "count": 0,
            "source": "Unavailable (fallback)",
            "status": "fallback",
        }


# Backwards-compatible integer wrapper for `fire_last_7`
def fetch_fire_last_7(
    lat: float,
    lon: float,
    radius_deg: float = 0.25,
    city_name: str = "city",
) -> int:
    """Return integer count of active fire detections within ~25 km over the past 7 days."""
    _ = city_name  # preserved for backwards compatibility
    return int(fetch_fire_activity(lat, lon, radius_deg=radius_deg)["count"])
