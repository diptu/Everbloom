
"""Data loading and preparation for the Seoul Bike experiment."""

from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd

from everbloom.common.preprocessing import standardize


def download_dataset(dataset_id: str) -> Path:
    """Download a Kaggle dataset and return its directory."""
    return Path(kagglehub.dataset_download(dataset_id))


def load_dataset(data_dir: Path) -> pd.DataFrame:
    """Load the CSV file from the dataset directory."""
    csv_files = list(data_dir.glob("*.csv"))

    if len(csv_files) != 1:
        raise ValueError(
            f"Expected exactly one CSV file, found {len(csv_files)}."
        )

    return pd.read_csv(csv_files[0], encoding="unicode_escape")


def prepare_features(
    df: pd.DataFrame,
    target: str,
    date_column: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Separate the target and encode categorical features."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    if df.isnull().any().any():
        missing = df.isnull().sum()
        raise ValueError(f"Dataset contains missing values:\n{missing}")

    y = df[target].to_numpy(dtype=np.float64)

    X = df.drop(columns=[target])

    if date_column and date_column in X.columns:
        X = X.drop(columns=[date_column])

    X = pd.get_dummies(
        X,
        drop_first=True,
        dtype=np.float64,
    )

    feature_names = X.columns.tolist()

    return X.to_numpy(dtype=np.float64), y, feature_names


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split features and targets into training and test sets."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(X))

    test_count = int(np.ceil(len(X) * test_size))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    return (
        X[train_indices],
        X[test_indices],
        y[train_indices],
        y[test_indices],
    )


def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize features using training-set statistics."""
    X_train_scaled, mean, std = standardize(X_train)
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled


def load_seoul_bike_data(
    dataset_id: str,
    target: str,
    date_column: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Download, prepare, split, and scale the Seoul Bike dataset."""
    data_dir = download_dataset(dataset_id)
    df = load_dataset(data_dir)

    X, y, feature_names = prepare_features(
        df,
        target=target,
        date_column=date_column,
    )

    X_train, X_test, y_train, y_test = split_dataset(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    X_train, X_test = scale_features(X_train, X_test)

    return X_train, X_test, y_train, y_test, feature_names
