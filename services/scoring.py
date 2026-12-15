"""
California Wildfire Forecast — shared multi-location scoring pipeline.

Orchestrates cached weather (Open-Meteo), satellite vegetation/LST (MODIS via
Google Earth Engine), and 7-day active fire (FIRMS) data fetching, stateless
18-feature engineering, XGBoost probability inference, decision margin
computation, and peak-day SHAP TreeExplainer attribution across locations.
"""

from __future__ import annotations

from typing import Any, Sequence

from services.explain import explain_prediction
from services.features import build_feature_timeseries
from services.fire import fetch_fire_activity
from services.locations import Location, classify_risk
from services.model import predict_fire_series
from services.modis import fetch_modis
from services.weather import fetch_weather_forecast
from ui.region_card import decision_margin, fmt_pct


# Fetch data, engineer 18 features, score probabilities, and compute SHAP per region
def score_locations(locations: Sequence[Location]) -> list[dict[str, Any]]:
    """Run the cached weather/MODIS/FIRMS + XGBoost + SHAP pipeline for each location."""
    results: list[dict[str, Any]] = []
    for loc in locations:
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

        results.append(
            {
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
        )
    return results
