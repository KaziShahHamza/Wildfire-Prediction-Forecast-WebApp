"""California Wildfire Forecast — stateless feature engineering pipeline."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd


def get_season(month: int) -> int:
    """Map calendar month (1–12) to model season encoding (0–3)."""
    if month in (12, 1, 2):
        return 0  # Winter
    if month in (3, 4, 5):
        return 1  # Spring
    if month in (6, 7, 8):
        return 2  # Summer
    return 3  # Fall


def fahrenheit_to_celsius(temp_f: float) -> float:
    """Convert temperature from Fahrenheit to Celsius."""
    return (float(temp_f) - 32.0) * (5.0 / 9.0)


def build_feature_timeseries(
    weather_days: Sequence[Mapping[str, Any]],
    modis: Mapping[str, float | None],
    fire_last_7: int,
) -> pd.DataFrame:
    """Build a sorted, date-deduplicated 18-feature DataFrame in memory.

    Computes ``TEMP_RANGE``, ``SEASON``, ``LST_C`` (in Celsius, with °F→°C
    air-temperature fallback when MODIS LST is unavailable), ``dryness``,
    and chronological 3-day / 7-day rolling means without mutating CSV files.
    """
    if not weather_days:
        return pd.DataFrame()

    df = pd.DataFrame([dict(day) for day in weather_days])

    # Ensure chronological order and zero duplicate dates
    df = (
        df.sort_values("DATE", kind="mergesort")
        .drop_duplicates(subset=["DATE"], keep="last")
        .reset_index(drop=True)
    )

    if "PERIOD" not in df.columns:
        df["PERIOD"] = "Forecast"

    # Attach MODIS satellite indices and 7-day fire activity
    ndvi_val = modis.get("NDVI")
    evi_val = modis.get("EVI")
    lst_val = modis.get("LST_C")

    df["NDVI"] = float(ndvi_val) if ndvi_val is not None and not pd.isna(ndvi_val) else 0.0
    df["EVI"] = float(evi_val) if evi_val is not None and not pd.isna(evi_val) else 0.0
    df["fire_last_7"] = int(fire_last_7)

    # Derived daily features (strictly preserving model unit invariants)
    df["TEMP_RANGE"] = df["MAX_TEMP"] - df["MIN_TEMP"]
    df["SEASON"] = df["MONTH"].astype(int).map(get_season)

    if lst_val is not None and not pd.isna(lst_val):
        df["LST_C"] = float(lst_val)
    else:
        avg_temp_f = (df["MAX_TEMP"] + df["MIN_TEMP"]) / 2.0
        df["LST_C"] = ((avg_temp_f - 32.0) * (5.0 / 9.0)).round(2)

    df["dryness"] = (df["MAX_TEMP"] - df["PRECIPITATION"]) / (df["PRECIPITATION"] + 1.0)

    # Chronological rolling features
    df["roll_precip_7"] = df["PRECIPITATION"].rolling(7, min_periods=1).mean()
    df["roll_wind_7"] = df["AVG_WIND_SPEED"].rolling(7, min_periods=1).mean()
    df["roll_temp_range_7"] = df["TEMP_RANGE"].rolling(7, min_periods=1).mean()
    df["roll_ndvi_3"] = df["NDVI"].rolling(3, min_periods=1).mean()
    df["roll_evi_3"] = df["EVI"].rolling(3, min_periods=1).mean()

    numeric_cols = df.select_dtypes(include=["number"]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0.0)

    return df


def update_history(row: dict[str, Any], city: str = "city") -> pd.DataFrame:
    """Backwards-compatible stateless wrapper around ``build_feature_timeseries``."""
    _ = city
    modis = {
        "NDVI": row.get("NDVI"),
        "EVI": row.get("EVI"),
        "LST_C": row.get("LST_C"),
    }
    fire_last_7 = int(row.get("fire_last_7", 0))
    return build_feature_timeseries([row], modis=modis, fire_last_7=fire_last_7)
