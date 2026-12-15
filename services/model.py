"""California Wildfire Forecast — cached XGBoost model loading and inference."""

from __future__ import annotations

from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "models/xgboost_wildfire_app.pkl"


@st.cache_resource(max_entries=2, show_spinner=False)
def load_model_bundle(model_path: str = MODEL_PATH) -> tuple[Any, list[str]]:
    """Load and cache the pre-trained XGBoost classifier and ordered feature list."""
    bundle = joblib.load(model_path)
    return bundle["model"], list(bundle["features"])


def get_feature_names() -> list[str]:
    """Return the exact ordered 18-feature schema expected by the model."""
    _, features = load_model_bundle()
    return features


def predict_fire(row: Mapping[str, Any]) -> float:
    """Return wildfire occurrence probability (0–1) for a single feature mapping."""
    model, features = load_model_bundle()
    x_df = pd.DataFrame([dict(row)])[features]
    prob = model.predict_proba(x_df)[0, 1]
    return float(prob)


def predict_fire_series(df: pd.DataFrame) -> np.ndarray:
    """Return wildfire occurrence probabilities (0–1) for every row in ``df``."""
    if df.empty:
        return np.array([], dtype=float)
    model, features = load_model_bundle()
    x_df = df[features]
    return model.predict_proba(x_df)[:, 1].astype(float)
