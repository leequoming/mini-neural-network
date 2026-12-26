# Ngoc Khoa
"""Unit tests for loss functions (TV1 - Moc 1)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from mini_nn.errors import ShapeMismatchError
from mini_nn.losses import MSE, Loss

FloatArray = NDArray[np.float64]


def _mse_numerical_gradient(
    loss_fn: MSE,
    y_pred: FloatArray,
    y_true: FloatArray,
    eps: float = 1e-6,
) -> FloatArray:
    """Estimate dL/dy_pred via central finite difference."""
    grad = np.zeros_like(y_pred, dtype=np.float64)
    for idx in np.ndindex(y_pred.shape):
        original = y_pred[idx]
        y_pred[idx] = original + eps
        loss_plus = loss_fn.forward(y_pred, y_true)
        y_pred[idx] = original - eps
        loss_minus = loss_fn.forward(y_pred, y_true)
        y_pred[idx] = original
        grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
    return grad


def test_loss_abc_and_repr() -> None:
    """Verify Loss ABC cannot be instantiated and MSE has clean repr."""
    with pytest.raises(TypeError):
        Loss()  # type: ignore[abstract]

    mse = MSE()
    assert mse.name == "MSE"
    assert repr(mse) == "MSE()"
    with pytest.raises(ValueError):
        MSE(name=" ")


def test_mse_forward_values() -> None:
    """Verify MSE forward returns exact scalar float values."""
    mse = MSE()
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

    zero_loss = mse.forward(y_true.copy(), y_true)
    assert isinstance(zero_loss, float)
    assert np.isclose(zero_loss, 0.0)

    y_pred = np.array([[2.0, 0.0], [3.0, 6.0]], dtype=np.float64)
    # Squared diffs: [1, 4, 0, 4] -> mean = 9 / 4 = 2.25
    loss_val = mse.forward(y_pred, y_true)
    assert isinstance(loss_val, float)
    assert np.isclose(loss_val, 2.25)


def test_mse_backward_gradient_check() -> None:
    """Verify MSE backward matches central finite difference across batch and features."""
    mse = MSE()
    y_pred = np.array([[0.2, 0.8], [0.9, -0.3], [0.4, 0.5]], dtype=np.float64)
    y_true = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], dtype=np.float64)

    mse.forward(y_pred, y_true)
    grad = mse.backward()
    num_grad = _mse_numerical_gradient(mse, y_pred.copy(), y_true)

    assert grad.shape == y_pred.shape
    assert grad.dtype == np.float64
    assert np.allclose(grad, num_grad, rtol=1e-5, atol=1e-6)


def test_mse_zero_gradient_when_exact_match() -> None:
    """Verify MSE gradient is all zeros when predictions equal targets."""
    mse = MSE()
    y = np.array([[1.0], [0.0], [1.0]], dtype=np.float64)
    mse.forward(y, y)
    assert np.allclose(mse.backward(), np.zeros_like(y))


def test_mse_errors() -> None:
    """Verify MSE raises appropriate errors on bad inputs or out-of-order calls."""
    mse = MSE()

    with pytest.raises(RuntimeError):
        mse.backward()
    with pytest.raises(TypeError):
        mse.forward([[1.0]], np.array([[1.0]], dtype=np.float64))  # type: ignore[arg-type]
    with pytest.raises(ShapeMismatchError):
        mse.forward(np.empty((0, 1), dtype=np.float64), np.empty((0, 1), dtype=np.float64))
    with pytest.raises(ShapeMismatchError):
        mse.forward(np.ones((2, 1), dtype=np.float64), np.ones((2, 2), dtype=np.float64))
