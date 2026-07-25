"""SHAP-based explanation utilities."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


# Friendly names for dashboard display
FEATURE_NAME_MAP = {
    "num__age": "Age",
    "num__duration": "Loan Duration",
    "num__credit_amount": "Credit Amount",

    "cat__housing_rent": "Housing = Rent",
    "cat__housing_own": "Housing = Own",
    "cat__housing_free": "Housing = Free",

    "cat__checking_account_little": "Checking Account = Little",
    "cat__checking_account_moderate": "Checking Account = Moderate",
    "cat__checking_account_rich": "Checking Account = Rich",
    "cat__checking_account_unknown": "Checking Account = Unknown",

    "cat__saving_accounts_little": "Savings = Little",
    "cat__saving_accounts_moderate": "Savings = Moderate",
    "cat__saving_accounts_rich": "Savings = Rich",
    "cat__saving_accounts_unknown": "Savings = Unknown",

    "cat__purpose_car": "Purpose = Car",
    "cat__purpose_business": "Purpose = Business",
    "cat__purpose_radio/television": "Purpose = Radio / Television",
    "cat__purpose_education": "Purpose = Education",
    "cat__purpose_repairs": "Purpose = Repairs",
    "cat__purpose_furniture/equipment": "Purpose = Furniture",

    "cat__sex_male": "Male",
    "cat__sex_female": "Female",

    "cat__job_0": "Job Level 0",
    "cat__job_1": "Job Level 1",
    "cat__job_2": "Job Level 2",
    "cat__job_3": "Job Level 3",
}


# ----------------------------------------------------------------------
# Prepare Pipeline
# ----------------------------------------------------------------------
def _prepare_pipeline_inputs(
    model: Any,
    X_train: pd.DataFrame,
    X_sample: pd.DataFrame,
):
    """Prepare transformed data and readable feature names."""

    preprocessor = model.named_steps["preprocessor"]

    transformed_train = preprocessor.transform(X_train)
    transformed_sample = preprocessor.transform(X_sample)

    raw_feature_names = preprocessor.get_feature_names_out().tolist()

    display_feature_names = [
        FEATURE_NAME_MAP.get(name, name)
        for name in raw_feature_names
    ]

    return (
        preprocessor,
        transformed_train,
        transformed_sample,
        raw_feature_names,
        display_feature_names,
    )


# ----------------------------------------------------------------------
# SHAP Value Formatter
# ----------------------------------------------------------------------
def _coerce_shap_values(values: Any) -> np.ndarray:
    """Convert SHAP outputs into a NumPy array."""

    if isinstance(values, shap.Explanation):
        values = values.values

    values = np.asarray(values)

    # Binary classification
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[-1] > 1 else values[:, :, 0]

    return values.astype(float)

# ----------------------------------------------------------------------
# Build Explainer
# ----------------------------------------------------------------------
def build_explainer(
    model: Any,
    X_train: pd.DataFrame,
):
    """Build a SHAP explainer."""

    (
        preprocessor,
        transformed_train,
        _,
        raw_feature_names,
        display_feature_names,
    ) = _prepare_pipeline_inputs(
        model,
        X_train,
        X_train,
    )

    estimator = model.named_steps["model"]

    try:
        explainer = shap.TreeExplainer(estimator)
    except Exception:
        try:
            explainer = shap.LinearExplainer(
                estimator,
                transformed_train,
            )
        except Exception:
            explainer = shap.Explainer(
                estimator,
                transformed_train,
            )

    return (
        explainer,
        preprocessor,
        transformed_train,
        raw_feature_names,
        display_feature_names,
    )


# ----------------------------------------------------------------------
# Explain Prediction
# ----------------------------------------------------------------------
def explain_single_prediction(
    model: Any,
    X_train: pd.DataFrame,
    X_sample: pd.DataFrame,
):
    """Generate SHAP explanation."""

    (
        explainer,
        preprocessor,
        _,
        raw_feature_names,
        display_feature_names,
    ) = build_explainer(
        model,
        X_train,
    )

    (
        _,
        _,
        transformed_sample,
        _,
        _,
    ) = _prepare_pipeline_inputs(
        model,
        X_train,
        X_sample,
    )

    try:
        shap_values = explainer(transformed_sample)
    except Exception:
        shap_values = explainer.shap_values(transformed_sample)

    values = _coerce_shap_values(shap_values)

    values = np.asarray(values)

    # Keep only the first explained sample
    if values.ndim == 2:
        values = values[0]

    # Handle rare SHAP outputs
    elif values.ndim == 3:
        values = values[0, :, 1] if values.shape[-1] > 1 else values[0, :, 0]

    values = np.ravel(values)

    feature_count = min(
        len(display_feature_names),
        values.size,
    )

    values = values[:feature_count]

    contribution_frame = (
        pd.DataFrame(
            {
                "feature": display_feature_names[:feature_count],
                "contribution": values,
            }
        )
        .sort_values(
            "contribution",
            key=lambda s: s.abs(),
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return {
        "shap_values": shap_values,
        "feature_names": display_feature_names[:feature_count],
        "contributions": contribution_frame,
    }


# ----------------------------------------------------------------------
# Summary Plot
# ----------------------------------------------------------------------
def plot_summary(
    shap_values: Any,
    feature_names: list[str],
):
    """Generate SHAP summary plot."""

    plt.figure(figsize=(12, 7), dpi=120)

    shap.summary_plot(
        shap_values,
        feature_names=feature_names,
        show=False,
        max_display=15,
    )

    plt.tight_layout()

    return plt.gcf()

# ----------------------------------------------------------------------
# Bar Plot
# ----------------------------------------------------------------------
def plot_bar(
    shap_values: Any,
    feature_names: list[str],
):
    """Generate SHAP bar plot."""

    plt.figure(figsize=(10, 6), dpi=120)

    shap.summary_plot(
        shap_values,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        max_display=15,
    )

    plt.tight_layout()

    return plt.gcf()