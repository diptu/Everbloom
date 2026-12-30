
"""
Linear regression from scratch using NumPy.
"""

import numpy as np


class LinearRegression:
    """Linear regression trained using batch gradient descent."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        epochs: int = 1000,
    ) -> None:
        """
        Initialize the model.

        Parameters
        ----------
        learning_rate : float
            Gradient descent step size.
        epochs : int
            Number of training iterations.
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w = None
        self.b = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the model using batch gradient descent.

        Parameters
        ----------
        X : np.ndarray
            Training features of shape (n_samples, n_features).
        y : np.ndarray
            Target values of shape (n_samples,).
        """
        n_samples, n_features = X.shape

        self.w = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.epochs):
            y_predicted = X @ self.w + self.b

            dw = (1 / n_samples) * (X.T @ (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values.

        Parameters
        ----------
        X : np.ndarray
            Input features of shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Predicted values of shape (n_samples,).
        """
        return X @ self.w + self.b
