"""
California Wildfire Forecast — shared multi-location scoring pipeline.

Orchestrates cached weather (Open-Meteo), satellite vegetation/LST (MODIS via
Google Earth Engine), and 7-day active fire (FIRMS) data fetching, stateless
18-feature engineering, XGBoost probability inference, decision margin
computation, and peak-day SHAP TreeExplainer attribution. Supports both
single-location progressive scoring and parallel multi-location batching.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Any, Sequence

from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

from services.explain import explain_prediction
from services.features import build_feature_timeseries
from services.fire import fetch_fire_activity
from services.locations import Location, classify_risk
from services.model import predict_fire_series
from services.modis import fetch_modis
from services.weather import fetch_weather_forecast
from ui.region_card import decision_margin, fmt_pct


# Fetch data, engineer 18 features, score probabilities, and compute SHAP for one area
def score_single_location(loc: Location) -> dict[str, Any]:
    """Run the cached weather/MODIS/FIRMS + XGBoost + SHAP pipeline for one location."""
    weather_days = fetch_weather_forecast(loc.lat, loc.lon, days=3, past_days=7)
    modis = fetch_modis(loc.lat, loc.lon)
    fire_info = fetch_fire_activity(loc.lat, loc.lon)
    fire_count = int(fire_info["count"])

    # Build stateless 10-day feature series and score all days in one batch
    ts_df = build_feature_timeseries(weather_days, modis=modis, fire_last_7=fire_count)
    ts_df["PROB"] = predict_fire_series(ts_df)
    ts_df["PROB_PERCENT"] = ts_df["PROB"].apply(lambda x: fmt_pct(x, 1))
    ts_df["MARGIN"] = ts_df["PROB"].apply(decision_margin)
    ts_df["MARGIN_PERCENT"] = ts_df["MARGIN"].apply(lambda x: fmt_pct(x, 1))

    # Identify peak risk within the 3-day forecast window for map + SHAP focus
    forecast_df = ts_df[ts_df["PERIOD"] == "Forecast"].reset_index(drop=True)
    peak_idx = int(forecast_df["PROB"].idxmax()) if not forecast_df.empty else 0
    peak_row = forecast_df.iloc[peak_idx] if not forecast_df.empty else ts_df.iloc[-1]
    peak_prob = float(peak_row["PROB"])

    return {
        "location": loc,
        "ts_df": ts_df,
        "forecast_df": forecast_df,
        "modis": modis,
        "fire_info": fire_info,
        "peak_prob": peak_prob,
        "peak_date": str(peak_row["DATE"]),
        "risk": classify_risk(peak_prob),
        "shap_info": explain_prediction(peak_row.to_dict(), top_n=8),
    }


# Score multiple California locations concurrently while preserving input order
def score_locations(locations: Sequence[Location]) -> list[dict[str, Any]]:
    """Score all active locations in parallel using ThreadPoolExecutor."""
    if not locations:
        return []
    if len(locations) == 1:
        return [score_single_location(locations[0])]

    ctx = get_script_run_ctx()

    def _worker(loc: Location) -> dict[str, Any]:
        if ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)
        return score_single_location(loc)

    max_workers = min(5, len(locations))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_worker, locations))
