"""
California Wildfire Forecast — MODIS satellite indices via Google Earth Engine.

Initializes Google Earth Engine using either cloud Service Account secrets
(`st.secrets["GEE"]["credentials"]`, `st.secrets["GEE_SERVICE_ACCOUNT"]`, or
the `GEE_SERVICE_ACCOUNT` env var) or local `earthengine authenticate`
credentials. Queries 5 km buffered recent mosaics of `MODIS/061/MOD13Q1`
(`NDVI`, `EVI`) and `MODIS/061/MOD11A1` (`LST_Day_1km` converted to °C).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from typing import Any

import ee
import streamlit as st

# Registered Google Cloud project for Earth Engine API billing/quota
GEE_PROJECT_ID = os.getenv("GEE_PROJECT_ID", "wildfire-prediction-477513")
# 5 km spatial buffer prevents single-pixel cloud-mask dropouts
MODIS_BUFFER_METERS = 5000


# Resolve GEE service account JSON from Streamlit secrets or environment
def _load_service_account_info() -> dict[str, Any] | None:
    """Load GEE service account JSON info from Streamlit secrets or environment.

    Supports:
    - ``st.secrets["GEE"]["credentials"]`` (JSON string or mapping)
    - ``st.secrets["GEE_SERVICE_ACCOUNT"]`` (TOML table or JSON string)
    - ``GEE_SERVICE_ACCOUNT`` environment variable (JSON string or file path)
    """
    raw: Any = None
    try:
        if "GEE" in st.secrets and "credentials" in st.secrets["GEE"]:
            raw = st.secrets["GEE"]["credentials"]
        elif "GEE_SERVICE_ACCOUNT" in st.secrets:
            raw = st.secrets["GEE_SERVICE_ACCOUNT"]
    except Exception:
        raw = None

    # Fall back to environment variable (JSON string or path to JSON key file)
    if raw is None:
        env_val = os.getenv("GEE_SERVICE_ACCOUNT", "").strip()
        if env_val:
            if os.path.isfile(env_val):
                with open(env_val, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            raw = env_val

    if raw is None:
        return None

    # strict=False tolerates raw newlines inside TOML multi-line private_key strings
    if isinstance(raw, str):
        return json.loads(raw.strip(), strict=False)

    # Convert Streamlit AttrDict / Mapping into a plain dict
    return dict(raw)


# Idempotent Earth Engine initializer cached once per Streamlit server process
@st.cache_resource(max_entries=2, show_spinner=False)
def init_earth_engine(project: str | None = None) -> bool:
    """Idempotently initialize Google Earth Engine (cached as a Streamlit resource).

    Supports cloud deployments via ``GEE_SERVICE_ACCOUNT`` (in ``st.secrets``
    or environment) and falls back to local ``earthengine authenticate``
    credentials with the configured Cloud Project ID.
    """
    target_project = project or GEE_PROJECT_ID
    sa_info = _load_service_account_info()

    if sa_info:
        # Cloud deployment path: authenticate with Service Account JSON key
        client_email = sa_info.get("client_email")
        sa_project = sa_info.get("project_id") or target_project
        credentials = ee.ServiceAccountCredentials(
            client_email,
            key_data=json.dumps(sa_info),
        )
        ee.Initialize(credentials=credentials, project=sa_project)
    else:
        # Local development path: use persistent `earthengine authenticate` token
        ee.Initialize(project=target_project)

    return True


# Reduce the most recent unmasked mosaic over a lookback window within `region`
def _reduce_recent_band(
    collection_id: str,
    band: str,
    region: ee.Geometry,
    scale: int,
    lookback_days: int = 30,
) -> float | None:
    """Fetch the most recent unmasked pixel mean within ``region`` over a lookback window."""
    end_dt = datetime.now(timezone.utc) + timedelta(days=1)
    start_dt = end_dt - timedelta(days=lookback_days)

    # Sort ascending so mosaic() places the newest clear-sky observation on top
    col = (
        ee.ImageCollection(collection_id)
        .select(band)
        .filterBounds(region)
        .filterDate(start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
        .sort("system:time_start", True)
    )

    composite = col.mosaic()
    val = composite.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=region,
        scale=scale,
        bestEffort=True,
    ).get(band)

    if val is None:
        return None
    result = val.getInfo()
    return float(result) if result is not None else None


# Cached MODIS vegetation (NDVI, EVI) and daytime LST (°C) fetcher (1-hr TTL)
@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def fetch_modis(lat: float, lon: float) -> dict[str, float | None]:
    """Fetch recent MODIS NDVI, EVI, and daytime LST (°C) around ``(lat, lon)``."""
    try:
        init_earth_engine()
        region = ee.Geometry.Point(lon, lat).buffer(MODIS_BUFFER_METERS)

        # MOD13Q1 is a 16-day composite; 45-day window guarantees >= 2 composites
        ndvi_raw = _reduce_recent_band(
            "MODIS/061/MOD13Q1", "NDVI", region, scale=250, lookback_days=45
        )
        evi_raw = _reduce_recent_band(
            "MODIS/061/MOD13Q1", "EVI", region, scale=250, lookback_days=45
        )
        # MOD11A1 is daily; 30-day mosaic recovers clear-sky LST through cloud cover
        lst_raw = _reduce_recent_band(
            "MODIS/061/MOD11A1", "LST_Day_1km", region, scale=1000, lookback_days=30
        )
    except Exception:
        return {"NDVI": None, "EVI": None, "LST_C": None}

    # Apply official MODIS scale factors (NDVI/EVI * 0.0001; LST Kelvin * 0.02 - 273.15)
    return {
        "NDVI": round(ndvi_raw * 0.0001, 4) if ndvi_raw is not None else None,
        "EVI": round(evi_raw * 0.0001, 4) if evi_raw is not None else None,
        "LST_C": round(lst_raw * 0.02 - 273.15, 2) if lst_raw is not None else None,
    }
