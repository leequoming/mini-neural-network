# Ngoc Khoa
"""Unit tests for core layers (TV1 - Moc 1)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from mini_nn.errors import ShapeMismatchError
from mini_nn.layers import ActivationLayer, Dense, Layer, ReLU, Sigmoid, TrainableLayer
from mini_nn.losses import MSE

FloatArray = NDArray[np.float64]


def _numerical_gradient(
    fn: Callable[[], float],
    target: FloatArray,
    eps: float = 1e-6,
) -> FloatArray:
    """Estimate gradient of scalar fn with respect to target via central difference."""
    grad = np.zeros_like(target, dtype=np.float64)
    for idx in np.ndindex(target.shape):
        original = target[idx]
        target[idx] = original + eps
        loss_plus = fn()
        target[idx] = original - eps
        loss_minus = fn()
        target[idx] = original
        grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
    return grad


def test_abc_and_two_level_inheritance() -> None:
    """Verify ABC cannot be instantiated and 2-level hierarchy holds."""
    with pytest.raises(TypeError):
        Layer()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        TrainableLayer()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        ActivationLayer()  # type: ignore[abstract]

    assert issubclass(Dense, TrainableLayer)
    assert issubclass(TrainableLayer, Layer)
    assert issubclass(ReLU, ActivationLayer)
    assert issubclass(Sigmoid, ActivationLayer)
    assert issubclass(ActivationLayer, Layer)


def test_layer_name_and_repr() -> None:
    """Verify layer naming, validation, and string representations."""
    dense = Dense(3, 2, seed=0)
    relu = ReLU(name="relu_1")
    sigmoid = Sigmoid()

    assert dense.name == "Dense"
    assert relu.name == "relu_1"
    assert "Dense(" in repr(dense)
    assert "ReLU(" in repr(relu)
    assert "Sigmoid(" in repr(sigmoid)

    with pytest.raises(ValueError):
        ReLU(name="   ")


def test_dense_init_validation_and_seed() -> None:
    """Verify Dense parameter validation and deterministic seed initialization."""
    d1 = Dense(4, 3, seed=42)
    d2 = Dense(4, 3, seed=42)

    assert d1.input_size == 4
    assert d1.output_size == 3
    assert d1.weights.shape == (4, 3)
    assert d1.bias.shape == (1, 3)
    assert d1.weights.dtype == np.float64
    assert d1.bias.dtype == np.float64
    assert np.array_equal(d1.weights, d2.weights)
    assert np.array_equal(d1.bias, d2.bias)

    with pytest.raises(ValueError):
        Dense(0, 3)
    with pytest.raises(ValueError):
        Dense(3, -1)
    with pytest.raises(ValueError):
        Dense(True, 2)


def test_dense_forward_and_backward_gradient_check() -> None:
    """Verify Dense forward values and backward gradients via finite differences."""
    layer = Dense(3, 2, seed=7)
    X = np.array([[1.0, -2.0, 0.5], [0.3, 1.5, -1.0], [-0.4, 0.2, 2.0]], dtype=np.float64)
    upstream = np.array([[0.5, -1.0], [1.2, 0.4], [-0.3, 0.8]], dtype=np.float64)

    # Check exact forward formula Y = X @ W + b
    out = layer.forward(X, training=True)
    expected = X @ layer.weights + layer.bias
    assert out.shape == (3, 2)
    assert out.dtype == np.float64
    assert np.allclose(out, expected)

    # Analytical gradients
    dX = layer.backward(upstream)
    (_, dW), (_, db) = layer.parameters()

    # Numerical gradients (batch size B=3 confirms no duplicate batch division)
    num_dX = _numerical_gradient(lambda: float(np.sum(layer.forward(X) * upstream)), X)
    num_dW = _numerical_gradient(lambda: float(np.sum(layer.forward(X) * upstream)), layer.weights)
    num_db = _numerical_gradient(lambda: float(np.sum(layer.forward(X) * upstream)), layer.bias)

    assert np.allclose(dX, num_dX, rtol=1e-5, atol=1e-6)
    assert np.allclose(dW, num_dW, rtol=1e-5, atol=1e-6)
    assert np.allclose(db, num_db, rtol=1e-5, atol=1e-6)


def test_dense_parameters_in_place_update() -> None:
    """Verify optimizer-style in-place updates modify Dense weights and bias."""
    layer = Dense(2, 2, seed=1)
    X = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    upstream = np.ones((2, 2), dtype=np.float64)

    w_before = layer.weights.copy()
    b_before = layer.bias.copy()

    layer.forward(X, training=True)
    layer.backward(upstream)
    for param, grad in layer.parameters():
        param -= 0.1 * grad

    assert not np.allclose(layer.weights, w_before)
    assert not np.allclose(layer.bias, b_before)


def test_dense_errors() -> None:
    """Verify Dense rejects invalid shapes and out-of-order backward calls."""
    layer = Dense(3, 2, seed=0)

    with pytest.raises(RuntimeError):
        layer.backward(np.ones((2, 2), dtype=np.float64))
    with pytest.raises(TypeError):
        layer.forward([[1.0, 2.0, 3.0]])  # type: ignore[arg-type]
    with pytest.raises(ShapeMismatchError):
        layer.forward(np.array([1.0, 2.0, 3.0], dtype=np.float64))
    with pytest.raises(ShapeMismatchError):
        layer.forward(np.empty((0, 3), dtype=np.float64))
    with pytest.raises(ShapeMismatchError):
        layer.forward(np.ones((2, 4), dtype=np.float64))

    layer.forward(np.ones((2, 3), dtype=np.float64))
    with pytest.raises(ShapeMismatchError):
        layer.backward(np.ones((2, 5), dtype=np.float64))
    with pytest.raises(ShapeMismatchError):
        layer.weights = np.ones((2, 2), dtype=np.float64)
    with pytest.raises(ShapeMismatchError):
        layer.bias = np.ones((2, 2), dtype=np.float64)


def test_relu_forward_backward_and_gradient_check() -> None:
    """Verify ReLU forward output, backward mask, and numerical gradient."""
    relu = ReLU()
    X = np.array([[-2.0, 0.5, 3.0], [1.2, -0.7, 0.4]], dtype=np.float64)
    upstream = np.array([[0.3, -0.5, 2.0], [1.0, 4.0, -1.5]], dtype=np.float64)

    out = relu.forward(X, training=True)
    assert np.allclose(out, np.array([[0.0, 0.5, 3.0], [1.2, 0.0, 0.4]]))
    assert relu.parameters() == []

    dX = relu.backward(upstream)
    num_dX = _numerical_gradient(lambda: float(np.sum(relu.forward(X) * upstream)), X)
    assert np.allclose(dX, num_dX, rtol=1e-5, atol=1e-6)


def test_sigmoid_forward_backward_and_stability() -> None:
    """Verify Sigmoid values, numerical stability, and gradient check."""
    sigmoid = Sigmoid()
    X = np.array([[-1.5, 0.0, 2.0], [0.5, -0.3, 1.0]], dtype=np.float64)
    upstream = np.array([[0.4, -0.7, 1.1], [-0.2, 0.9, 0.5]], dtype=np.float64)

    out = sigmoid.forward(X, training=True)
    assert np.isclose(out[0, 1], 0.5)
    assert np.all((out > 0.0) & (out < 1.0))
    assert sigmoid.parameters() == []

    dX = sigmoid.backward(upstream)
    num_dX = _numerical_gradient(lambda: float(np.sum(sigmoid.forward(X) * upstream)), X)
    assert np.allclose(dX, num_dX, rtol=1e-5, atol=1e-6)

    # Extreme values must stay finite without overflow
    extreme = sigmoid.forward(np.array([[-1000.0, 1000.0]], dtype=np.float64))
    assert np.all(np.isfinite(extreme))


def test_activation_errors() -> None:
    """Verify activation layers raise errors on invalid calls or shapes."""
    relu = ReLU()
    with pytest.raises(RuntimeError):
        relu.backward(np.ones((2, 2), dtype=np.float64))

    relu.forward(np.ones((2, 3), dtype=np.float64))
    with pytest.raises(ShapeMismatchError):
        relu.backward(np.ones((2, 2), dtype=np.float64))


def test_end_to_end_layers_and_mse_no_duplicate_scaling() -> None:
    """Verify chained Dense -> ReLU -> Dense -> Sigmoid -> MSE matches finite difference."""
    d1 = Dense(2, 3, seed=10)
    act1 = ReLU()
    d2 = Dense(3, 1, seed=20)
    act2 = Sigmoid()
    loss_fn = MSE()

    X = np.array([[0.2, -0.5], [1.0, 0.3], [-0.8, 0.7], [0.4, 0.9]], dtype=np.float64)
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)

    def forward_loss() -> float:
        h = act1.forward(d1.forward(X, training=True), training=True)
        y_pred = act2.forward(d2.forward(h, training=True), training=True)
        return loss_fn.forward(y_pred, y)

    forward_loss()
    grad = loss_fn.backward()
    grad = d2.backward(act2.backward(grad))
    d1.backward(act1.backward(grad))

    (_, dW1), (_, db1) = d1.parameters()
    (_, dW2), (_, db2) = d2.parameters()

    assert np.allclose(dW1, _numerical_gradient(forward_loss, d1.weights), rtol=1e-5, atol=1e-6)
    assert np.allclose(db1, _numerical_gradient(forward_loss, d1.bias), rtol=1e-5, atol=1e-6)
    assert np.allclose(dW2, _numerical_gradient(forward_loss, d2.weights), rtol=1e-5, atol=1e-6)
    assert np.allclose(db2, _numerical_gradient(forward_loss, d2.bias), rtol=1e-5, atol=1e-6)
