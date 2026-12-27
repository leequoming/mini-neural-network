from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .errors import ShapeMismatchError
from .history import EpochResult, History
from .losses import Loss
from .optimizer import Optimizer
from .protocols import Array, LayerProtocol, Parameter


class Sequential:
    """Sequential model that connects layers in a fixed order."""

    def __init__(self, layers: Sequence[LayerProtocol]) -> None:
        """Initialize the model with a sequence of layers."""
        self.layers: list[LayerProtocol] = list(layers)
        self.optimizer: Optimizer | None = None
        self.loss: Loss | None = None

    def forward(self, X: Array, training: bool = False) -> Array:
        """Pass input X through all layers in order."""
        for layer in self.layers:
            X = layer.forward(X, training)
        return X

    def backward(self, grad: Array) -> Array:
        """Propagate gradients backward through all layers."""
        for layer in self.layers[::-1]:
            grad = layer.backward(grad)
        return grad

    def parameters(self) -> list[Parameter]:
        """Collect trainable parameter-gradient pairs from all layers."""
        para: list[Parameter] = []

        for layer in self.layers:
            para += layer.parameters()

        return para

    def compile(self, optimizer: Optimizer, loss: Loss) -> None:
        """Configure the optimizer and loss function."""
        self.optimizer = optimizer
        self.loss = loss

    def _shuffle_data(
        self,
        X: Array,
        y: Array,
        rng: np.random.Generator,
    ) -> tuple[Array, Array]:
        """Shuffle samples and labels using the same permutation."""
        indices = rng.permutation(len(X))
        Xnew = X[indices]
        ynew = y[indices]

        return Xnew, ynew

    def fit(
        self,
        X: Array,
        y: Array,
        epochs: int = 1,
        batch_size: int = 1,
        validation_data: tuple[Array, Array] | None = None,
        seed: int | None = None,
        shuffle: bool = False,
    ) -> History:
        """Train the model using mini-batches and return epoch history."""
        self._validate_data(X, y)
        self._check_compiled()

        assert self.loss is not None
        assert self.optimizer is not None

        self._validate_fit_params(epochs, batch_size)

        if validation_data is not None:
            self._validate_data(*validation_data)

        rng = np.random.default_rng(seed)
        history = History()

        for epoch in range(1, epochs + 1):

            if shuffle:
                X_train, y_train = self._shuffle_data(X, y, rng)
            else:
                X_train, y_train = X, y

            for i in range(0, len(X_train), batch_size):

                X_batch = X_train[i:i + batch_size]
                y_batch = y_train[i:i + batch_size]

                y_pred = self.forward(X_batch, training=True)

                self.loss.forward(y_pred, y_batch)
                gradient = self.loss.backward()

                self.backward(gradient)

                parameters = self.parameters()
                self.optimizer.step(parameters)

            if validation_data is not None:
                history.append(EpochResult(
                    epoch,
                    *self.evaluate(X, y),
                    *self.evaluate(*validation_data),
                ))
            else:
                history.append(EpochResult(epoch, *self.evaluate(X, y)))

        return history

    def predict(self, X: Array) -> Array:
        """Return model predictions in inference mode."""
        return self.forward(X, training=False)

    def evaluate(self, X_test: Array, y_test: Array) -> tuple[float, float]:
        """Return loss and classification accuracy without updating weights."""
        self._validate_data(X_test, y_test)
        self._check_compiled()
        assert self.loss is not None

        y_pred = self.predict(X_test)

        if y_pred.ndim != 2:
            raise ShapeMismatchError("Predictions must be two-dimensional")

        if y_pred.shape != y_test.shape:
            raise ShapeMismatchError("Predictions and targets must have the same shape")

        loss = self.loss.forward(y_pred, y_test)

        labels: NDArray[np.bool_] | NDArray[np.intp]
        y_true: Array | NDArray[np.intp]
        if y_pred.shape[1] == 1:
            labels = (y_pred >= 0.5).reshape(-1)
            y_true = y_test.reshape(-1)
        else:
            labels = np.argmax(y_pred, axis=1)
            y_true = np.argmax(y_test, axis=1)

        accuracy = float(np.mean(labels == y_true))

        return float(loss), accuracy

    def _validate_data(self, X: Array, y: Array) -> None:
        """Validate non-empty 2D arrays with matching sample counts."""
        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("X and y must be numpy arrays")

        if X.ndim != 2:
            raise ShapeMismatchError("X must be two-dimensional")

        if y.ndim != 2:
            raise ShapeMismatchError("y must be two-dimensional")

        if X.size == 0 or y.size == 0:
            raise ShapeMismatchError("X and y must not be empty")

        if len(X) != len(y):
            raise ShapeMismatchError("X and y must have the same number of samples")

    def _check_compiled(self) -> None:
        """Ensure the optimizer and loss function have been configured."""
        if self.optimizer is None or self.loss is None:
            raise RuntimeError("Model must be compiled before training or evaluation")

    def _validate_fit_params(self, epochs: int, batch_size: int) -> None:
        """Ensure epochs and batch_size are positive integers."""
        if (
            isinstance(epochs, bool)
            or isinstance(batch_size, bool)
            or not isinstance(epochs, int)
            or not isinstance(batch_size, int)
        ):
            raise TypeError("epochs and batch_size must be integers")
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")

    def __repr__(self) -> str:
        """Return a string representation of the model."""
        return f"Sequential({self.layers})"
