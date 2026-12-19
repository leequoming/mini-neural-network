import numpy as np
from abc import ABC, abstractmethod
from .errors import ShapeMismatchError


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
