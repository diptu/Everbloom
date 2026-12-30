
"""Run the NumPy linear regression experiment."""

from pathlib import Path

import numpy as np
import yaml

from everbloom.supervised.linear_regression.numpy.model import LinearRegression

from .data import load_seoul_bike_data


CONFIG_PATH = Path(__file__).parent / "configs" / "seoul_bike.yaml"


def load_config() -> dict:
    """Load experiment configuration."""
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float]:
    """Calculate mean squared error and R-squared."""
    mse = float(np.mean((y_true - y_pred) ** 2))

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")

    return mse, r2


def main() -> None:
    """Execute the linear regression experiment."""
    config = load_config()

    dataset_config = config["dataset"]
    model_config = config["model"]

    X_train, X_test, y_train, y_test, feature_names = (
        load_seoul_bike_data(
            dataset_id=dataset_config["kaggle_id"],
            target=dataset_config["target"],
            date_column=dataset_config["date_column"],
            test_size=dataset_config["test_size"],
            random_state=dataset_config["random_state"],
        )
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Number of features: {len(feature_names)}")

    model = LinearRegression(
        learning_rate=model_config["learning_rate"],
        epochs=model_config["epochs"],
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse, r2 = evaluate(y_test, y_pred)

    print("\nEvaluation")
    print("-" * 40)
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R-squared:          {r2:.4f}")

    print("\nLearned Parameters")
    print("-" * 40)
    print(f"Weights: {model.w}")
    print(f"Bias:    {model.b}")


if __name__ == "__main__":
    main()
