from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Parameter = tuple[Array, Array]


class LayerProtocol(Protocol):
    """Define the common interface for neural network layers."""

    def forward(self, X: Array, training: bool = False) -> Array:
        """Compute the forward pass."""
        ...

    def backward(self, grad: Array) -> Array:
        """Compute the backward pass."""
        ...

    def parameters(self) -> list[Parameter]:
        """Return trainable parameter-gradient pairs."""
        ...
