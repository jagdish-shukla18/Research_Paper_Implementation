"""Prediction helpers for the Streamlit application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def load_model_bundle() -> tuple[Any, dict[str, Any]]:
    """Load the trained model and metadata from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("The trained model is not available yet. Train the project first.")

    with METADATA_PATH.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    model = joblib.load(MODEL_PATH)
    return model, metadata


def classify_risk(probability: float) -> str:
    """Convert a probability into a simple risk category."""
    if probability < 0.3:
        return "Low"
    if probability < 0.7:
        return "Medium"
    return "High"


def predict_customer_risk(customer_data: dict[str, Any], feature_columns: list[str]) -> tuple[float, str]:
    """Predict the probability and category for a single customer."""
    model, _ = load_model_bundle()
    frame = pd.DataFrame([customer_data], columns=feature_columns)
    probability = float(model.predict_proba(frame)[:, 1][0])
    category = classify_risk(probability)
    return probability, category
