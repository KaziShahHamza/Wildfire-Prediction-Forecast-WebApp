"""
California Wildfire Forecast — cached XGBoost model loading and inference.

Loads the serialized joblib bundle (`models/xgboost_wildfire_app.pkl`) once
per Streamlit server process via `@st.cache_resource` and exposes single-row
(`predict_fire`) and vectorized (`predict_fire_series`) probability helpers
strictly aligned to the model's 18-feature schema.
"""

from __future__ import annotations

from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Relative path to the bundled XGBoost classifier + ordered feature list
MODEL_PATH = "models/xgboost_wildfire_app.pkl"


# Load and cache the XGBoost model bundle once per process
@st.cache_resource(max_entries=2, show_spinner=False)
def load_model_bundle(model_path: str = MODEL_PATH) -> tuple[Any, list[str]]:
    """Load and cache the pre-trained XGBoost classifier and ordered feature list."""
    bundle = joblib.load(model_path)
    return bundle["model"], list(bundle["features"])


# Return the exact 18-column feature order expected by the classifier
def get_feature_names() -> list[str]:
    """Return the exact ordered 18-feature schema expected by the model."""
    _, features = load_model_bundle()
    return features


# Predict wildfire occurrence probability (0–1) for a single feature dict
def predict_fire(row: Mapping[str, Any]) -> float:
    """Return wildfire occurrence probability (0–1) for a single feature mapping."""
    model, features = load_model_bundle()
    x_df = pd.DataFrame([dict(row)])[features]
    prob = model.predict_proba(x_df)[0, 1]
    return float(prob)


# Vectorized batch inference across a multi-day feature DataFrame
def predict_fire_series(df: pd.DataFrame) -> np.ndarray:
    """Return wildfire occurrence probabilities (0–1) for every row in ``df``."""
    if df.empty:
        return np.array([], dtype=float)
    model, features = load_model_bundle()
    x_df = df[features]
    return model.predict_proba(x_df)[:, 1].astype(float)
