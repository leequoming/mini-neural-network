import numpy as np
import pytest

from mini_nn.optimizer import SGD, Adam


def test_sgd_step() -> None:
    W = np.array([1.0, 2.0])
    W_grad = np.array([0.5, 1.0])
    optimizer = SGD(lr=0.1)
    optimizer.step([(W, W_grad)])
    expected = np.array([0.95, 1.9])
    np.testing.assert_allclose(W, expected)


def test_adam_first_step() -> None:
    W = np.array([1.0, 2.0])
    W_grad = np.array([0.5, 1.0])
    optimizer = Adam(lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)
    optimizer.step([(W, W_grad)])
    expected = np.array([0.999, 1.999])
    np.testing.assert_allclose(W, expected, atol=1e-8, rtol=0)
    assert optimizer.t == 1


def test_adam_multiple_steps() -> None:
    W = np.array([1.0, 2.0])
    dW = np.array([0.5, 1.0])
    lr = 0.001
    eps = 1e-8
    N = 100
    optimizer = Adam(lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)
    W_initial = W.copy()
    for _ in range(N):
        optimizer.step([(W, dW)])
    expected = W_initial - N * lr * dW / (np.abs(dW) + eps)
    np.testing.assert_allclose(W, expected)
    assert optimizer.t == N


def test_sgd_multiple_parameters() -> None:
    N = 10
    W = np.array([1.0, 2.0])
    dW = np.array([0.5, 1.0])
    b = np.array([3.0])
    db = np.array([2.0])
    optimizer = SGD(lr=0.1)
    for _ in range(N):
        optimizer.step([(W, dW), (b, db)])
    expected_W = np.array([0.5, 1.0])
    expected_b = np.array([1.0])
    np.testing.assert_allclose(W, expected_W)
    np.testing.assert_allclose(b, expected_b)


def test_adam_changing_gradients() -> None:
    N = 10
    W = np.array([1.0])
    dW1 = np.array([1.0])
    dW2 = np.array([-1.0])
    optimizer = Adam(lr=0.001)
    for _ in range(N):
        optimizer.step([(W, dW1)])
        optimizer.step([(W, dW2)])
    expected_W = np.array([0.9983057927297893])
    expected_t = 2 * N
    np.testing.assert_allclose(W, expected_W)
    assert optimizer.t == expected_t


@pytest.mark.parametrize("bad_lr", [0.0, -0.01, float("nan"), float("inf"), True])
def test_invalid_lr(bad_lr: float) -> None:
    with pytest.raises(ValueError):
        SGD(lr=bad_lr)
    with pytest.raises(ValueError):
        Adam(lr=bad_lr)


def test_invalid_adam_params() -> None:
    with pytest.raises(ValueError):
        Adam(beta1=1.0)
    with pytest.raises(ValueError):
        Adam(beta2=-0.1)
    with pytest.raises(ValueError):
        Adam(eps=0.0)
