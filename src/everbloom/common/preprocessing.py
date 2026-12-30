
"""Common preprocessing utilities."""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def standardize(
    X: FloatArray,
    *,
    mean: FloatArray | None = None,
    std: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Standardize features using the mean and standard deviation.

    Parameters
    ----------
    X : FloatArray
        Input features of shape (n_samples, n_features).
    mean : FloatArray | None, default=None
        Feature means. Computed from X if not provided.
    std : FloatArray | None, default=None
        Feature standard deviations. Computed from X if not provided.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray]
        Standardized features, feature means, and feature standard deviations.
    """
    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if X.shape[0] == 0:
        raise ValueError("X must contain at least one sample.")

    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")

    if mean is None:
        mean = X.mean(axis=0)

    if std is None:
        std = X.std(axis=0)

    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)

    if mean.shape != (X.shape[1],):
        raise ValueError("mean must have shape (n_features,).")

    if std.shape != (X.shape[1],):
        raise ValueError("std must have shape (n_features,).")

    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("mean and std must contain only finite values.")

    if np.any(std < 0):
        raise ValueError("std cannot contain negative values.")

    # Avoid division by zero for constant features.
    safe_std = np.where(std == 0, 1.0, std)

    X_scaled = (X - mean) / safe_std

    return X_scaled, mean, safe_std
