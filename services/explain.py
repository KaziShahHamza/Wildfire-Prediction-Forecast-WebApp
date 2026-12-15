"""
California Wildfire Forecast — SHAP TreeExplainer feature attribution.

Wraps the cached `XGBClassifier` in a cached `shap.TreeExplainer` to compute
exact per-feature log-odds contributions for any forecast row. Also builds
an Apache ECharts horizontal diverging bar-chart option highlighting the top
factors pushing wildfire risk up or down.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd
import shap
import streamlit as st

from services.model import load_model_bundle

# Human-readable labels (with units) for all 18 model features
FEATURE_LABELS: dict[str, str] = {
    "fire_last_7": "Active fires (7d)",
    "LST_C": "Land surface temp (°C)",
    "PRECIPITATION": "Daily precip (in)",
    "MAX_TEMP": "Max air temp (°F)",
    "MIN_TEMP": "Min air temp (°F)",
    "AVG_WIND_SPEED": "Wind speed (mph)",
    "DAY_OF_YEAR": "Day of year",
    "MONTH": "Month",
    "NDVI": "Vegetation (NDVI)",
    "EVI": "Vegetation (EVI)",
    "TEMP_RANGE": "Diurnal temp range (°F)",
    "SEASON": "Season",
    "dryness": "Dryness index",
    "roll_precip_7": "7d avg precip (in)",
    "roll_wind_7": "7d avg wind (mph)",
    "roll_temp_range_7": "7d avg temp range (°F)",
    "roll_ndvi_3": "3d avg NDVI",
    "roll_evi_3": "3d avg EVI",
}


# Build and cache the SHAP TreeExplainer once per Streamlit server process
@st.cache_resource(max_entries=2, show_spinner=False)
def load_shap_explainer() -> shap.TreeExplainer:
    """Create and cache a SHAP TreeExplainer for the bundled XGBoost model."""
    model, _ = load_model_bundle()
    return shap.TreeExplainer(model)


# Compute exact SHAP log-odds attributions and top N risk drivers for one row
def explain_prediction(row: Mapping[str, Any], top_n: int = 8) -> dict[str, Any]:
    """Compute per-feature SHAP log-odds attributions for a single prediction row."""
    _, features = load_model_bundle()
    explainer = load_shap_explainer()

    x_df = pd.DataFrame([dict(row)])[features]
    raw_sv = np.asarray(explainer.shap_values(x_df), dtype=float).ravel()
    base_val = float(np.asarray(explainer.expected_value, dtype=float).ravel()[0])

    # Convert summed log-odds back to probability to verify attribution consistency
    log_odds = base_val + float(raw_sv.sum())
    prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, log_odds))))

    records = []
    for feat, sval in zip(features, raw_sv):
        fval = float(x_df.iloc[0][feat])
        records.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": round(fval, 3),
                "shap_value": round(float(sval), 4),
                "abs_shap": abs(float(sval)),
                "direction": "Increases risk" if sval >= 0 else "Reduces risk",
            }
        )

    # Sort by absolute impact; reverse top_n so largest bar sits at top of chart
    all_df = pd.DataFrame(records).sort_values("abs_shap", ascending=False).reset_index(drop=True)
    top_df = all_df.head(top_n).iloc[::-1].reset_index(drop=True)

    return {
        "base_value": base_val,
        "log_odds": log_odds,
        "probability": prob,
        "all_drivers": all_df,
        "top_drivers": top_df,
    }


# Construct an ECharts horizontal diverging bar-chart spec for SHAP drivers
def build_shap_bar_option(top_drivers: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Build an ECharts horizontal diverging bar chart spec for SHAP drivers."""
    chart_df = pd.DataFrame(
        {
            "driver": [
                f"{row['label']} ({row['value']:.2f})" for _, row in top_drivers.iterrows()
            ],
            "Increases risk": [
                row["shap_value"] if row["shap_value"] > 0 else 0.0
                for _, row in top_drivers.iterrows()
            ],
            "Reduces risk": [
                row["shap_value"] if row["shap_value"] < 0 else 0.0
                for _, row in top_drivers.iterrows()
            ],
        }
    )

    option: dict[str, Any] = {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": "4%", "right": "6%", "top": 36, "bottom": 28, "containLabel": True},
        "dataset": {"source": chart_df},
        "xAxis": {
            "type": "value",
            "name": "SHAP (log-odds)",
            "nameLocation": "middle",
            "nameGap": 20,
        },
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "name": "Increases risk",
                "stack": "shap",
                "itemStyle": {"color": "#dc2626"},
                "encode": {"x": "Increases risk", "y": "driver"},
            },
            {
                "type": "bar",
                "name": "Reduces risk",
                "stack": "shap",
                "itemStyle": {"color": "#0284c7"},
                "encode": {"x": "Reduces risk", "y": "driver"},
            },
        ],
    }
    return option, chart_df
