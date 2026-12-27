import numpy as np
import pytest

from mini_nn.errors import ShapeMismatchError
from mini_nn.layers import Dense
from mini_nn.losses import MSE
from mini_nn.model import Sequential
from mini_nn.optimizer import SGD


def test_shuffle_data() -> None:
    X = np.array([[2.8, 7.3], [0.9, 1.0], [3.0, 2.1], [4.0, 1.5], [2.1, 6.0]])
    y = np.array([[4.3, 6.7], [6.3, 3.6], [2.1, 3.2], [5.0, 1.0], [7.0, 2.0]])
    model = Sequential([])
    rng = np.random.default_rng(1000000)
    Xnew, ynew = model._shuffle_data(X, y, rng)
    assert Xnew.shape == X.shape
    assert ynew.shape == y.shape
    rng_expected = np.random.default_rng(1000000)
    indices = rng_expected.permutation(len(X))
    np.testing.assert_array_equal(Xnew, X[indices])
    np.testing.assert_array_equal(ynew, y[indices])


def test_invalid_data() -> None:
    X = np.array([[2.8, 7.3], [0.9, 1.0], [3.0, 2.1]])
    y = np.array([[4.3, 6.7], [6.3, 3.6]])
    model = Sequential([])
    with pytest.raises(ShapeMismatchError):
        model._validate_data(X, y)


def test_fit_without_compile() -> None:
    model = Sequential([])
    X = np.array([[2.8, 7.3], [0.9, 1.0]])
    y = np.array([[4.3, 6.7], [6.3, 3.6]])
    with pytest.raises(RuntimeError):
        model.fit(X, y)

def test_fit_records_epoch_metrics() -> None:
    """Check training, mini-batches, validation and History integration."""
    X = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    y = np.array([[0.0], [1.0], [1.0]], dtype=np.float64)
    layer = Dense(1, 1, seed=0)
    layer.weights = np.zeros((1, 1), dtype=np.float64)
    layer.bias = np.zeros((1, 1), dtype=np.float64)
    model = Sequential([layer])
    model.compile(SGD(lr=0.1), MSE())
    initial_loss, _ = model.evaluate(X, y)

    history = model.fit(
        X, y, epochs=3, batch_size=2, validation_data=(X, y),
        seed=42, shuffle=True,
    )
    assert len(history) == 3
    assert history[-1].epoch == 3
    assert history[-1].loss < initial_loss
    loss, accuracy = model.evaluate(X, y)
    assert history[-1].loss == pytest.approx(loss)
    assert history[-1].accuracy == pytest.approx(accuracy)
    assert history[-1].val_loss == pytest.approx(loss)
    assert history[-1].val_accuracy == pytest.approx(accuracy)


def test_evaluate_multiclass() -> None:
    """Check that evaluate compares classes rather than probabilities."""
    predictions = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float64)
    y = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    model = Sequential([])
    model.compile(SGD(lr=0.1), MSE())
    loss, accuracy = model.evaluate(predictions, y)
    assert loss == pytest.approx(0.325)
    assert accuracy == pytest.approx(0.5)
