"""Training entry point for the credit risk project."""

from __future__ import annotations

from pathlib import Path

from src.preprocessing import load_dataset, prepare_training_data
from src.training import train_models


def main() -> None:
    """Run preprocessing and model training end to end."""
    data_path = Path(__file__).resolve().parent / "data" / "german_credit.csv"
    data = load_dataset(str(data_path))
    prepared = prepare_training_data(data, target_column="risk")

    results, best_model, best_model_name = train_models(
        prepared["X_train"],
        prepared["X_test"],
        prepared["y_train"],
        prepared["y_test"],
        prepared["preprocessor"],
        prepared["feature_columns"],
    )

    print(f"Best model: {best_model_name}")
    for result in results:
        print(result)


if __name__ == "__main__":
    main()
