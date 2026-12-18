import numpy as np


import numpy as np

class Dense:
    def __init__(self, w: list = [[3.]]):
        self.W = np.array(w)
        self.dW = np.zeros_like(self.W)

    def forward(self, X, training=False):
        self.X = X
        return X @ self.W

    def backward(self, grad):
        self.dW = self.X.T @ grad
        return grad @ self.W.T

    def parameters(self):
        return [(self.W, self.dW)]


class ReLU:
    def forward(self, X, training=False):
        self.X = X
        return np.maximum(0, X)

    def backward(self, grad):
        return grad * (self.X > 0)

    def parameters(self):
        return []


class MSE:
    """Loss function"""
    def forward(self, y_pred, y_true):
        self.diff = y_pred - y_true
        return np.mean(self.diff ** 2)

    def backward(self):
        return 2 * self.diff / self.diff.size


dense = Dense()
relu = ReLU()
loss = MSE()

X = np.array([[2.0]])
y = np.array([[4.0]])

z = dense.forward(X)
y_pred = relu.forward(z)
error = loss.forward(y_pred, y)

print(z)
print(y_pred)
print(error)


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

    def fit(self, X, y, epochs: int = 1, batch_size: int = 1):
        for epoch in range(epochs):
            for i in range(0, len(X), batch_size):
                X_batch, y_batch = X[i:i + batch_size], y[i:i + batch_size]
                y_pred = self.forward(X_batch, training = True)
                loss = self.loss.forward(y_pred, y_batch)
                gradient = self.loss.backward()
                self.backward(gradient)
                parameters = self.parameters()
                self.optimizer.step(parameters)

    def predict(self, X):
        return self.forward(X, training = False)

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        loss = self.loss.forward(y_pred, y_test)
        labels = np.argmax(y_pred, axis = 1)
        accuracy = np.mean(labels == y_test)
        return loss, accuracy

    
class Adam:
    pass


class Optimizer:
    def __init__(self, lr: int):
        self.lr = lr

    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self):
        pass