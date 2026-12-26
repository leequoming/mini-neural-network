# Ngoc Khoa
"""Loss functions (TV1 - Moc 1)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from .errors import ShapeMismatchError

FloatArray = NDArray[np.float64]


class Loss(ABC):
    """Abstract base class for all loss functions."""

    def __init__(self, name: str | None = None) -> None:
        """Initialize the loss function with an optional name."""
        if name is not None and not name.strip():
            raise ValueError("Loss name cannot be empty.")
        self._name: str = name.strip() if name else self.__class__.__name__

    @property
    def name(self) -> str:
        """Return the read-only loss name."""
        return self._name

    @abstractmethod
    def forward(self, y_pred: FloatArray, y_true: FloatArray) -> float:
        """Compute scalar loss value from predictions and targets."""

    @abstractmethod
    def backward(self) -> FloatArray:
        """Compute gradient dL/dy_pred using arrays cached in forward."""

    @staticmethod
    def _validate_pair(y_pred: object, y_true: object) -> tuple[FloatArray, FloatArray]:
        """Validate matching non-empty ndarrays and cast both to float64."""
        if not isinstance(y_pred, np.ndarray) or not isinstance(y_true, np.ndarray):
            raise TypeError("y_pred and y_true must be numpy ndarrays.")
        if y_pred.size == 0 or y_true.size == 0:
            raise ShapeMismatchError("y_pred and y_true must not be empty.")
        if y_pred.shape != y_true.shape:
            raise ShapeMismatchError(
                f"Shape mismatch: y_pred {y_pred.shape} vs y_true {y_true.shape}."
            )
        return (
            np.asarray(y_pred, dtype=np.float64),
            np.asarray(y_true, dtype=np.float64),
        )

    def __repr__(self) -> str:
        """Return string representation of the loss."""
        return f"{self.__class__.__name__}()"


class MSE(Loss):
    """Mean Squared Error loss: mean((y_pred - y_true) ** 2)."""

    def __init__(self, name: str | None = None) -> None:
        """Initialize MSE with empty forward caches."""
        super().__init__(name)
        self._y_pred: FloatArray | None = None
        self._y_true: FloatArray | None = None

    def forward(self, y_pred: FloatArray, y_true: FloatArray) -> float:
        """Compute MSE scalar loss and cache inputs for backward."""
        pred, target = self._validate_pair(y_pred, y_true)
        self._y_pred = pred
        self._y_true = target
        return float(np.mean((pred - target) ** 2))

    def backward(self) -> FloatArray:
        """Compute gradient 2 * (y_pred - y_true) / N matching forward mean."""
        if self._y_pred is None or self._y_true is None:
            raise RuntimeError("Must call forward before backward.")
        # Normalize by total number of elements to match np.mean in forward
        return np.asarray(
            (2.0 / self._y_pred.size) * (self._y_pred - self._y_true),
            dtype=np.float64,
        )
