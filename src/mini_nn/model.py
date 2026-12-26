import numpy as np
from numpy.typing import NDArray
from .errors import ShapeMismatchError
from .history import History, EpochResult


class Sequential:
    def __init__(self, layers: list):
        self.layers = list(layers)
        self.optimizer = None
        self.loss = None

    def forward(self, X, training: bool = False):
        for layer in self.layers:
            X = layer.forward(X, training)
        return X

    def backward(self, grad):
        for layer in self.layers[::-1]:
            grad = layer.backward(grad)
        return grad        

    def parameters(self):
        para = []
        for layer in self.layers:
            para += layer.parameters()
        return para
    
    def compile(self, optimizer, loss):
        self.optimizer = optimizer
        self.loss = loss

    def _shuffle_data(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        indices = rng.permutation(len(X))
        Xnew = X[indices]
        ynew = y[indices]
        return Xnew, ynew
        
    def fit(self, X, y, epochs: int = 1, batch_size: int = 1, validation_data = None, seed: int | None = None, shuffle = False):
        self._validate_data(X, y)
        self._check_compiled()
        self._validate_fit_params(epochs, batch_size)
        rng = np.random.default_rng(seed)
        history = History()
        for epoch in range(1, epochs + 1):
            if shuffle:
                X_train, y_train = self._shuffle_data(X, y, rng)
            else:
                X_train, y_train = X, y
            for i in range(0, len(X), batch_size):
                X_batch, y_batch = X_train[i:i + batch_size], y_train[i:i + batch_size]
                y_pred = self.forward(X_batch, training = True)
                loss = self.loss.forward(y_pred, y_batch)
                gradient = self.loss.backward()
                self.backward(gradient)
                parameters = self.parameters()
                self.optimizer.step(parameters)
            if validation_data:
                history.append(EpochResult(epoch, * self.evaluate(X, y), *self.evaluate(*validation_data)))
            else:
                history.append(EpochResult(epoch, * self.evaluate(X, y)))
        return history

    def predict(self, X):
        return self.forward(X, training = False)

    def evaluate(self, X_test, y_test):
        self._validate_data(X_test, y_test)
        y_pred = self.predict(X_test)
        loss = self.loss.forward(y_pred, y_test)

        if y_test.shape[1] == 1:
            labels = (y_pred >= 0.5).reshape(-1)
            y_true = y_test.reshape(-1)
        else:
            labels = np.argmax(y_pred, axis = 1)
            y_true = np.argmax(y_test, axis = 1)
        accuracy = np.mean(labels == y_test)
        return loss, accuracy

    def _validate_data(self, X: Array, y: Array) -> None:
        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("X and y must be numpy arrays")

        if X.ndim != 2:
            raise ShapeMismatchError("X must be two-dimensional")

        if y.ndim not in {1, 2}:
            raise ShapeMismatchError("y must be one- or two-dimensional")

        if X.size == 0 or y.size == 0:
            raise ShapeMismatchError("X and y must not be empty")

        if len(X) != len(y):
            raise ShapeMismatchError("X and y must have the same number of samples")

    def _check_compiled(self) -> None:
        if self.optimizer is None or self.loss is None:
            raise AttributeError

    def _validate_fit_params(self, epochs: int, batch_size: int) -> None:
        if not isinstance(epochs, int) or not isinstance(batch_size, int):
            raise TypeError("epochs and batch_size must be integers")
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
