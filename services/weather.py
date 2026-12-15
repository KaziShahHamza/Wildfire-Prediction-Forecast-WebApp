"""
California Wildfire Forecast — Open-Meteo daily weather service.

Fetches 7 historical days + 3 forecast days (10 days total) in a single
Open-Meteo `/v1/forecast` request using the `America/Los_Angeles` timezone.
Converts metric API outputs (mm, °C, km/h) into the US customary units
expected by the pre-trained XGBoost model (inches, °F, mph) and caches
responses for 30 minutes via `@st.cache_data`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import requests
import streamlit as st

# Open-Meteo forecast endpoint and daily meteorological variables requested
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_FIELDS = [
    "precipitation_sum",
    "temperature_2m_max",
    "temperature_2m_min",
    "wind_speed_10m_max",
]


# Convert one Open-Meteo metric daily record into model-ready US customary units
def _convert_daily_record(
    date_str: str,
    precip_mm: float | None,
    tmax_c: float | None,
    tmin_c: float | None,
    wind_kmh: float | None,
    period: str,
) -> dict[str, Any]:
    """Convert Open-Meteo metric daily values into the model's US customary units."""
    dt = datetime.fromisoformat(date_str)
    # Guard against occasional null API values with safe seasonal defaults
    precip_val = float(precip_mm) if precip_mm is not None else 0.0
    tmax_val = float(tmax_c) if tmax_c is not None else 20.0
    tmin_val = float(tmin_c) if tmin_c is not None else 10.0
    wind_val = float(wind_kmh) if wind_kmh is not None else 0.0

    # Unit invariants: inches, °F, and mph (required by xgboost_wildfire_app.pkl)
    precip_in = precip_val / 25.4
    tmax_f = (tmax_val * 9.0 / 5.0) + 32.0
    tmin_f = (tmin_val * 9.0 / 5.0) + 32.0
    wind_mph = wind_val * 0.621371

    return {
        "DATE": date_str,
        "PERIOD": period,
        "PRECIPITATION": round(precip_in, 3),
        "MAX_TEMP": round(tmax_f, 2),
        "MIN_TEMP": round(tmin_f, 2),
        "AVG_WIND_SPEED": round(wind_mph, 2),
        "DAY_OF_YEAR": dt.timetuple().tm_yday,
        "MONTH": dt.month,
    }


# Convenience wrapper to fetch only today's weather for a single point
def fetch_weather(lat: float, lon: float) -> dict[str, Any]:
    """Fetch today's weather for ``(lat, lon)``."""
    days = fetch_weather_forecast(lat, lon, days=1, past_days=0)
    return days[0]


# Cached 10-day weather fetcher (7 historical + 3 forecast days, 30-min TTL)
@st.cache_data(ttl=1800, max_entries=128, show_spinner=False)
def fetch_weather_forecast(
    lat: float,
    lon: float,
    days: int = 3,
    past_days: int = 7,
) -> list[dict[str, Any]]:
    """Fetch ``past_days`` historical + ``days`` forecast weather records in one call.

    Returns a chronologically ordered list of dicts labeled ``PERIOD="Historical"``
    or ``PERIOD="Forecast"`` in the exact units expected by the XGBoost model.
    """
    params = {
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "daily": DAILY_FIELDS,
        "past_days": past_days,
        "forecast_days": days,
        "timezone": "America/Los_Angeles",
    }

    resp = requests.get(OPEN_METEO_URL, params=params, timeout=15)
    resp.raise_for_status()
    daily = resp.json()["daily"]

    # Unpack parallel daily arrays returned by Open-Meteo
    times = daily["time"]
    precips = daily["precipitation_sum"]
    tmaxs = daily["temperature_2m_max"]
    tmins = daily["temperature_2m_min"]
    winds = daily["wind_speed_10m_max"]

    # Index where the 3-day forecast window begins
    total = len(times)
    forecast_start = max(0, total - days)

    records: list[dict[str, Any]] = []
    for i in range(total):
        period = "Historical" if i < forecast_start else "Forecast"
        records.append(
            _convert_daily_record(
                date_str=times[i],
                precip_mm=precips[i],
                tmax_c=tmaxs[i],
                tmin_c=tmins[i],
                wind_kmh=winds[i],
                period=period,
            )
        )

    return records
