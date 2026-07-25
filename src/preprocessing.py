"""Data loading and preprocessing utilities for the credit risk project."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_DATA_PATH = DATA_DIR / "german_credit_data.csv"


def create_sample_dataset() -> pd.DataFrame:
    """Create a small German-credit-style sample dataset when no CSV is available."""
    rng = np.random.default_rng(42)
    n_rows = 400

    age = rng.integers(18, 75, size=n_rows)
    sex = rng.choice(["male", "female"], size=n_rows, p=[0.7, 0.3])
    job = rng.choice(["0", "1", "2", "3"], size=n_rows, p=[0.2, 0.4, 0.3, 0.1])
    housing = rng.choice(["own", "rent", "free"], size=n_rows, p=[0.5, 0.3, 0.2])
    saving_accounts = rng.choice(
        ["little", "moderate", "quite rich", "rich", "unknown"],
        size=n_rows,
        p=[0.35, 0.25, 0.1, 0.05, 0.25],
    )
    checking_account = rng.choice(
        ["little", "moderate", "rich", "unknown"],
        size=n_rows,
        p=[0.4, 0.25, 0.1, 0.25],
    )
    credit_amount = np.clip(rng.normal(3000, 1500, size=n_rows), 250, 20000).astype(int)
    duration = rng.integers(6, 60, size=n_rows)
    purpose = rng.choice(
        ["car", "furniture/equipment", "radio/television", "education", "repairs", "business"],
        size=n_rows,
        p=[0.3, 0.2, 0.15, 0.10, 0.10, 0.15],
    )

    risk_score = (
        (duration > 24).astype(float) * 0.35
        + (credit_amount > 4000).astype(float) * 0.30
        + (np.array([x == "rent" for x in housing], dtype=float)) * 0.20
        + (np.array([x in {"little", "unknown"} for x in saving_accounts], dtype=float)) * 0.20
        + (np.array([x in {"little", "unknown"} for x in checking_account], dtype=float)) * 0.20
        + (np.array([x == "0" for x in job], dtype=float)) * 0.10
    )
    risk_prob = np.clip(risk_score + rng.normal(0, 0.08, size=n_rows), 0, 1)
    risk = np.where(risk_prob > 0.5, "bad", "good")

    return pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "job": job,
            "housing": housing,
            "saving_accounts": saving_accounts,
            "checking_account": checking_account,
            "credit_amount": credit_amount,
            "duration": duration,
            "purpose": purpose,
            "risk": risk,
        }
    )


def load_dataset(data_path: str | None = None) -> pd.DataFrame:
    """Load the dataset from disk or create a sample fallback when unavailable."""
    path = Path(data_path) if data_path else DEFAULT_DATA_PATH
    if path.exists():
        data = pd.read_csv(path)
    else:
        data = create_sample_dataset()
    return data


def encode_target(series: pd.Series) -> np.ndarray:
    """Convert target labels to binary values: good -> 0, bad -> 1."""
    cleaned = series.astype(str).str.strip().str.lower()
    mapping = {"good": 0, "bad": 1, "0": 0, "1": 1}
    encoded = cleaned.map(mapping)
    if encoded.isna().any():
        raise ValueError(
            "The target column must contain values like 'good'/'bad' or 0/1."
        )
    return encoded.to_numpy()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create a preprocessing transformer for numeric and categorical columns."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def prepare_training_data(
    data: pd.DataFrame,
    target_column: str = "risk",
) -> dict[str, Any]:
    """Prepare train/test data and a fitted preprocessor for model training."""
    if target_column not in data.columns:
        raise KeyError(f"Column '{target_column}' was not found in the dataset.")

    features = data.drop(columns=[target_column]).copy()
    target = encode_target(data[target_column])

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )

    preprocessor = build_preprocessor(X_train)
    preprocessor.fit(X_train)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_columns": features.columns.tolist(),
    }


def build_feature_frame(customer_data: dict[str, Any], feature_columns: list[str]) -> pd.DataFrame:
    """Create a one-row DataFrame from user input for prediction."""
    row = {column: customer_data.get(column, np.nan) for column in feature_columns}
    return pd.DataFrame([row], columns=feature_columns)
