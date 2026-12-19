import numpy as np
from abc import ABC, abstractmethod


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

        if y_test.shape[1] == 1:
            labels = (y_pred >= 0.5).reshape(-1)
            y_true = y_test.reshape(-1)
        else:
            labels = np.argmax(y_pred, axis = 1)
            y_true = np.argmax(y_test, axis = 1)
        accuracy = np.mean(labels == y_test)
        return loss, accuracy

    
class Optimizer(ABC):
    def __init__(self, lr: float):
        self.lr = lr

    @abstractmethod
    def step(self, paras):
        pass


class SGD(Optimizer):
    def step(self, paras):
        for param, grad in paras:
            param -= (self.lr * grad)


class Adam(Optimizer):
    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.99, eps: float = 1e-8):
        super.__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}

    def step(self, paras):
        if not paras: return
        self.t += 1
        for para, grad in paras:
            key = id(para)
            if key not in self.m:
                self.m[key] = np.zeros_like(para)
                self.v[key] = np.zeros_like(para)
            m_W = self.m[key]
            v_W = self.v[key]
            m_W = self.beta1 * m_W + (1 - self.beta1) * grad
            v_W = self.beta2 * v_W + (1 - self.beta2) * grad**2            
            self.m[key] = m_W
            self.v[key] = v_W
            m = m_W / (1 - self.beta1**self.t)
            v = v_W / (1 - self.beta2**self.t)
            para -= self.lr * m / ((v**0.5) + self.eps)
