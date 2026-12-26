# Ngoc Khoa
"""Core neural network layers (TV1 - Moc 1)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from .errors import ShapeMismatchError

FloatArray = NDArray[np.float64]


class Layer(ABC):
    """Abstract base class for all neural network layers."""

    def __init__(self, name: str | None = None) -> None:
        """Initialize the layer with an optional name."""
        if name is not None and not name.strip():
            raise ValueError("Layer name cannot be empty.")
        self._name: str = name.strip() if name else self.__class__.__name__

    @property
    def name(self) -> str:
        """Return the read-only layer name."""
        return self._name

    @abstractmethod
    def forward(self, X: FloatArray, training: bool = False) -> FloatArray:
        """Compute forward pass for input X of shape (B, in_features)."""

    @abstractmethod
    def backward(self, grad: FloatArray) -> FloatArray:
        """Compute backward pass gradient dL/dX from upstream grad."""

    def parameters(self) -> list[tuple[FloatArray, FloatArray]]:
        """Return trainable (param, grad) pairs (empty by default)."""
        return []

    @staticmethod
    def _validate_2d_array(arr: object, label: str = "input") -> FloatArray:
        """Validate non-empty 2D ndarray and cast to float64."""
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{label} must be a numpy ndarray.")
        if arr.ndim != 2 or arr.size == 0:
            raise ShapeMismatchError(f"{label} must be a non-empty 2D array.")
        return np.asarray(arr, dtype=np.float64)

    def __repr__(self) -> str:
        """Return string representation of the layer."""
        return f"{self.__class__.__name__}(name={self._name!r})"


class TrainableLayer(Layer):
    """Intermediate base class for layers with learnable parameters."""

    def __init__(self, name: str | None = None) -> None:
        """Initialize a trainable layer."""
        super().__init__(name)

    @abstractmethod
    def parameters(self) -> list[tuple[FloatArray, FloatArray]]:
        """Return trainable (parameter, gradient) pairs."""


class ActivationLayer(Layer):
    """Intermediate base class for element-wise activation layers."""

    def __init__(self, name: str | None = None) -> None:
        """Initialize an activation layer with an empty forward cache."""
        super().__init__(name)
        self._cache: FloatArray | None = None

    def _validate_grad(self, grad: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Ensure forward was called and grad matches cached shape."""
        if self._cache is None:
            raise RuntimeError("Must call forward before backward.")
        grad_arr = self._validate_2d_array(grad, "grad")
        if grad_arr.shape != self._cache.shape:
            raise ShapeMismatchError(
                f"Expected grad shape {self._cache.shape}, got {grad_arr.shape}."
            )
        return grad_arr, self._cache


class Dense(TrainableLayer):
    """Fully connected linear layer computing Y = X @ W + b."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        seed: int | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize Dense weights, bias, and gradient buffers."""
        super().__init__(name)
        if isinstance(input_size, bool) or not isinstance(input_size, int) or input_size <= 0:
            raise ValueError("input_size must be a positive integer.")
        if isinstance(output_size, bool) or not isinstance(output_size, int) or output_size <= 0:
            raise ValueError("output_size must be a positive integer.")

        self._input_size: int = input_size
        self._output_size: int = output_size
        self._last_input: FloatArray | None = None

        # He-style initialization scaled by sqrt(2 / input_size)
        rng = np.random.default_rng(seed)
        scale = float(np.sqrt(2.0 / input_size))
        self._weights: FloatArray = np.asarray(
            rng.standard_normal((input_size, output_size)) * scale,
            dtype=np.float64,
        )
        self._bias: FloatArray = np.zeros((1, output_size), dtype=np.float64)
        self._dW: FloatArray = np.zeros_like(self._weights)
        self._db: FloatArray = np.zeros_like(self._bias)

    @property
    def input_size(self) -> int:
        """Return number of input features."""
        return self._input_size

    @property
    def output_size(self) -> int:
        """Return number of output features."""
        return self._output_size

    @property
    def weights(self) -> FloatArray:
        """Return weight matrix of shape (input_size, output_size)."""
        return self._weights

    @weights.setter
    def weights(self, value: FloatArray) -> None:
        """Set weight matrix after validating its shape."""
        arr = self._validate_2d_array(value, "weights")
        expected = (self._input_size, self._output_size)
        if arr.shape != expected:
            raise ShapeMismatchError(f"Expected weights shape {expected}, got {arr.shape}.")
        self._weights[...] = arr

    @property
    def bias(self) -> FloatArray:
        """Return bias vector of shape (1, output_size)."""
        return self._bias

    @bias.setter
    def bias(self, value: FloatArray) -> None:
        """Set bias vector after validating its shape."""
        arr = self._validate_2d_array(value, "bias")
        expected = (1, self._output_size)
        if arr.shape != expected:
            raise ShapeMismatchError(f"Expected bias shape {expected}, got {arr.shape}.")
        self._bias[...] = arr

    def forward(self, X: FloatArray, training: bool = False) -> FloatArray:
        """Compute Y = X @ W + b and cache input X."""
        _ = training
        X_arr = self._validate_2d_array(X, "X")
        if X_arr.shape[1] != self._input_size:
            raise ShapeMismatchError(
                f"Expected {self._input_size} input features, got {X_arr.shape[1]}."
            )
        self._last_input = X_arr
        return np.asarray(X_arr @ self._weights + self._bias, dtype=np.float64)

    def backward(self, grad: FloatArray) -> FloatArray:
        """Compute parameter gradients (no extra batch division) and return dX."""
        if self._last_input is None:
            raise RuntimeError("Must call forward before backward.")
        grad_arr = self._validate_2d_array(grad, "grad")
        expected = (self._last_input.shape[0], self._output_size)
        if grad_arr.shape != expected:
            raise ShapeMismatchError(f"Expected grad shape {expected}, got {grad_arr.shape}.")

        # Loss handles batch normalization; Dense does not divide by batch size again
        self._dW[...] = self._last_input.T @ grad_arr
        self._db[...] = np.sum(grad_arr, axis=0, keepdims=True)
        return np.asarray(grad_arr @ self._weights.T, dtype=np.float64)

    def parameters(self) -> list[tuple[FloatArray, FloatArray]]:
        """Return references to (weights, dW) and (bias, db) for in-place updates."""
        return [(self._weights, self._dW), (self._bias, self._db)]

    def __repr__(self) -> str:
        """Return string representation with layer dimensions."""
        return (
            f"Dense(input_size={self._input_size}, "
            f"output_size={self._output_size}, name={self._name!r})"
        )


class ReLU(ActivationLayer):
    """Rectified Linear Unit activation: max(0, X)."""

    def __init__(self, name: str | None = None) -> None:
        """Initialize ReLU activation layer."""
        super().__init__(name)

    def forward(self, X: FloatArray, training: bool = False) -> FloatArray:
        """Apply ReLU element-wise and cache input X."""
        _ = training
        X_arr = self._validate_2d_array(X, "X")
        self._cache = X_arr
        return np.asarray(np.maximum(0.0, X_arr), dtype=np.float64)

    def backward(self, grad: FloatArray) -> FloatArray:
        """Pass upstream gradient where cached input > 0, zero elsewhere."""
        grad_arr, X_arr = self._validate_grad(grad)
        return np.asarray(grad_arr * (X_arr > 0.0), dtype=np.float64)


class Sigmoid(ActivationLayer):
    """Sigmoid activation: 1 / (1 + exp(-X))."""

    def __init__(self, name: str | None = None) -> None:
        """Initialize Sigmoid activation layer."""
        super().__init__(name)

    def forward(self, X: FloatArray, training: bool = False) -> FloatArray:
        """Apply numerically stable sigmoid and cache output."""
        _ = training
        X_arr = self._validate_2d_array(X, "X")
        # Clip extreme values to prevent exp overflow
        clipped = np.clip(X_arr, -500.0, 500.0)
        out = np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)
        self._cache = out
        return out

    def backward(self, grad: FloatArray) -> FloatArray:
        """Compute gradient using grad * out * (1 - out)."""
        grad_arr, out = self._validate_grad(grad)
        return np.asarray(grad_arr * out * (1.0 - out), dtype=np.float64)
