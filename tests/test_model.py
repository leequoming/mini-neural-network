import numpy as np
import pytest

from mini_nn.model import Sequential
from mini_nn.errors import ShapeMismatchError, NeuralNetError


def test_shuffle_data() -> None:
    X = np.array([[2.8, 7.3], [0.9, 1.0], [3.0, 2.1], [4.0, 1.5], [2.1, 6.0]])
    y = np.array([[4.3, 6.7], [6.3, 3.6], [2.1, 3.2], [5.0, 1.0], [7.0, 2.0]])
    model = Sequential()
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
    model = Sequential()
    with pytest.raises(ShapeMismatchError):
        model._validate_data(X, y)


def test_fit_without_compile():
    model = Sequential()
    X = np.array([[2.8, 7.3], [0.9, 1.0]])
    y = np.array([[4.3, 6.7], [6.3, 3.6]])
    model = Sequential()
    with pytest.raises(NeuralNetError):
        model.fit(X, y)
