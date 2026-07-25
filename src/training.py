"""Model training, evaluation, and artifact saving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODELS_DIR / "best_model.joblib"
REPORT_PATH = MODELS_DIR / "model_report.json"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series | list[int] | None,
) -> dict[str, float | list[list[int]]]:
    """Evaluate a fitted model with standard binary classification metrics."""
    if y_test is None:
        raise ValueError("y_test must be provided for evaluation.")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def train_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series | list[int],
    y_test: pd.Series | list[int],
    preprocessor: Any,
    feature_columns: list[str],
) -> tuple[list[dict[str, Any]], Pipeline, str]:
    """Train logistic regression, random forest, and XGBoost models and pick the best."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=4,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        ),
    }

    results: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", estimator)],
        )
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        result = {"model": name, **metrics}
        results.append(result)
        trained_models[name] = pipeline

    best_result = max(results, key=lambda item: (item["roc_auc"], item["f1_score"]))
    best_model_name = best_result["model"]
    best_pipeline = trained_models[best_model_name]

    joblib.dump(best_pipeline, MODEL_PATH)
    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    with METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "best_model": best_model_name,
                "feature_columns": feature_columns,
                "target": "risk",
            },
            handle,
            indent=2,
        )

    return results, best_pipeline, best_model_name
