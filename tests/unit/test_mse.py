import numpy as np
from everbloom.deep_learning.ann.numpy.losses.mse import mean_squared_error


def test_mean_squared_error() -> None:
    y_true = np.array([10, 20, 30, 40, 50])
    y_pred = np.array([12, 18, 32, 38, 48])
    assert mean_squared_error(y_true, y_pred) == 4.0
