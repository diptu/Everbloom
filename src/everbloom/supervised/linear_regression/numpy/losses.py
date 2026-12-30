"""Mean Squared Error (MSE) loss function.

Mean Squared Error (MSE) is a metric used to measure how well a model's
predictions match the actual values. It calculates the average of the squared
differences between predicted and actual values.
"""

import numpy as np


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate the Mean Squared Error (MSE) between true and predicted values.

    The formula for the mean squared error is:

    Formula:
        MSE = (1 / n) * sum((y_true_i - y_pred_i)^2) for i = 1..n

    where `n` is the number of observations, `y_true_i` is the actual value
    of the i-th observation, and `y_pred_i` is the predicted value.

    Parameters
    ----------
    y_true : numpy.ndarray
        Array of actual (ground truth) values.
    y_pred : numpy.ndarray
        Array of predicted values.

    Returns
    -------
    float
        The Mean Squared Error between `y_true` and `y_pred`.

    Examples
    --------
    >>> import numpy as np
    >>> y_true = np.array([10, 20, 30, 40, 50])
    >>> y_pred = np.array([12, 18, 32, 38, 48])
    >>> float(mean_squared_error(y_true, y_pred))
    4.0
    """
    return float(np.mean((y_true - y_pred) ** 2))
