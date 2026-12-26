from abc import ABC, abstractmethod

import numpy as np

from .protocols import Array, Parameter


class Optimizer(ABC):
    """Abstract base class for all optimizers."""
    def __init__(self, lr: float) -> None:
        """Initialize the optimizer with a learning rate."""
        self.lr = lr

    @abstractmethod
    def step(self, paras: list[Parameter]) -> None:
        """Update trainable parameters using their gradients."""
        pass

    def __repr__(self) -> str:
        """Return a string representation of the optimizer."""
        return f"{self.__class__.__name__}(lr={self.lr})"
    

class SGD(Optimizer):
    """Stochastic gradient descent optimizer."""

    def step(self, paras: list[Parameter]) -> None:
        """Update parameters using gradient descent."""
        for param, grad in paras:
            param -= (self.lr * grad)


class Adam(Optimizer):
    """Adaptive moment estimation optimizer."""
    def __init__(self,
                lr: float = 0.001,
                beta1: float = 0.9, beta2: float = 0.99,
                eps: float = 1e-8
    ) -> None:
        """Initialize Adam hyperparameters and moment buffers."""
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m: dict[int, Array] = {}
        self.v: dict[int, Array] = {}

    def step(self, paras: list[Parameter]) -> None:
        """Update parameters using bias-corrected adaptive moments."""
        if not paras:
            return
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
