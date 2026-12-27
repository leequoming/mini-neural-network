# Minh
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from mini_nn.errors import ShapeMismatchError
from mini_nn.tensor import NoGrad, Tensor


def _numerical_gradient(
    fn: Callable[[NDArray[np.float64]], float],
    x: NDArray[np.float64],
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """calc derivatives using (f(x+h) - f(x-h)) / (2h)"""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=[["readonly"]])
    while not it.finished:
        idx = it.multi_index
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        grad[idx] = (fn(x_plus) - fn(x_minus)) / (2.0 * eps)
        it.iternext()
    return grad

@pytest.fixture
def sample_matrices() -> tuple[Tensor, Tensor, Tensor]:
    """create X(3, 4), W(4, 2), b(1, 2) with default seed 123 """
    rng = np.random.default_rng(123)
    x = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    w = Tensor(rng.normal(size=(4, 2)), requires_grad=True)
    b = Tensor(rng.normal(size=(1, 2)), requires_grad=True)
    return x, w, b

@pytest.mark.parametrize(
    ("a_val", "b_val"),
    [(2.0, 3.0), (-4.5, 1.5), (0.0, 5.0)],
)
def test_scalar_add_mul_sub(a_val: float, b_val: float) -> None:
    """check basic derivative for + * - undirected """
    a = Tensor(a_val, requires_grad=True)
    b = Tensor(b_val, requires_grad=True)
    y = a * b + a - 2.0 * b
    # dy/da = b + 1, dy/db = a - 2
    y.backward()

    assert np.isclose(y.item(), a_val * b_val + a_val - 2.0 * b_val)
    assert np.isclose(a.grad, b_val + 1.0)
    assert np.isclose(b.grad, a_val - 2.0)

def test_repeated_branch_and_diamond_graph() -> None:
    x = Tensor(3.0, requires_grad=True)
    a = x + x
    b = x * x
    y = a * b + x
    # dy/dx = 6x^2 + 1 = 55
    y.backward()

    assert np.isclose(y.item(), 2.0 * (3.0**3) + 3.0)
    assert np.isclose(x.grad, 6.0 * (3.0**2) + 1.0)

def test_matmul_and_broadcasting_against_finite_diff(
    sample_matrices: tuple[Tensor, Tensor, Tensor],
) -> None: 
    x, w, b = sample_matrices
    loss = ((x @ w + b).relu() ** 2).mean()
    loss.backward()

    def loss_of_x(arr: NDArray[np.float64]) -> float:
        out = np.maximum(0.0, arr @ w.data + b.data)
        return float(np.mean(out**2))

    def loss_of_w(arr: NDArray[np.float64]) -> float:
        out = np.maximum(0.0, x.data @ arr + b.data)
        return float(np.mean(out**2))

    def loss_of_b(arr: NDArray[np.float64]) -> float:
        out = np.maximum(0.0, x.data @ w.data + arr)
        return float(np.mean(out**2))

    assert np.allclose(x.grad, _numerical_gradient(loss_of_x, x.data), atol=1e-5)
    assert np.allclose(w.grad, _numerical_gradient(loss_of_w, w.data), atol=1e-5)
    assert np.allclose(b.grad, _numerical_gradient(loss_of_b, b.data), atol=1e-5)
    assert b.grad.shape == (1, 2)

def test_no_grad_context_manager() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    assert Tensor.is_grad_enabled() is True

    with NoGrad():
        assert Tensor.is_grad_enabled() is False
        y = x * 3.0 + 1.0
        assert y.requires_grad is False
        assert y.op == ""

    assert Tensor.is_grad_enabled() is True

    with pytest.raises(RuntimeError), NoGrad():
        raise RuntimeError("Emulation error")
    assert Tensor.is_grad_enabled() is True

def test_invalid_inputs_and_shape_error() -> None:
    """check exception with NaN/Inf or shape mismatch"""
    with pytest.raises(ValueError, match="NaN"):
        Tensor([1.0, np.nan])

    a = Tensor(np.ones((2,3)), requires_grad=True)
    b = Tensor(np.ones((4,2)), requires_grad=True)
    with pytest.raises(ShapeMismatchError):
        _ = a @ b

    with pytest.raises(ShapeMismatchError):
        a.backward()


def test_copy_and_constructors() -> None:
    before = Tensor.created_count()
    z = Tensor.zeros((2, 2), requires_grad=True)
    o = Tensor.ones((2, 2))
    f = Tensor.from_array([[1.0, 2.0]], requires_grad=True)
    assert Tensor.created_count() >= before + 3
    assert np.all(z.data == 0.0)
    assert np.all(o.data == 1.0)

    d = f.data
    d[0, 0] = 999.0
    assert f.data[0, 0] == pytest.approx(1.0)

    g = f.grad
    g[0, 0] = 999.0
    assert f.grad[0, 0] == pytest.approx(0.0)
