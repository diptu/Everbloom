import numpy as np

from .model import LinearRegression


def make_predictions(
    model: LinearRegression,
    X: np.ndarray,
) -> np.ndarray:
    """Generate predictions using a trained linear regression model.

    Parameters
    ----------
    model : LinearRegressionModel
        Trained linear regression model.
    X : np.ndarray
        Input feature matrix of shape (n_samples, n_features).

    Returns
    -------
    np.ndarray
        Predicted target values of shape (n_samples,).
    """
    return model.forward(X)