from __future__ import annotations

import numpy as np

from .layers import Dense, ReLU, Sigmoid
from .losses import MSE
from .model import Sequential
from .optimizer import Adam
from .tensor import Tensor


def main() -> None:
    """Run a simple XOR and Tensor example."""
    X = np.array(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=np.float64,
    )
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)

    model = Sequential(
        [
            Dense(2, 8, seed=42),
            ReLU(),
            Dense(8, 1, seed=43),
            Sigmoid(),
        ]
    )
    model.compile(Adam(lr=0.05), MSE())
    history = model.fit(X, y, epochs=200, batch_size=4, seed=42, shuffle=True)

    best = history.best(key=lambda r: r.loss)
    loss, acc = model.evaluate(X, y)

    print("XOR results:")
    print(f"best epoch: {best.epoch}, loss: {best.loss:.4f}")
    print(f"final loss: {loss:.4f}, accuracy: {acc:.2f}")

    x = Tensor([[1.0, 2.0]], requires_grad=True)
    w = Tensor([[3.0], [-1.0]], requires_grad=True)
    out = (x @ w).sum()
    out.backward()
    print(f"Tensor out: {out.item():.2f}, x.grad: {x.grad.tolist()}, w.grad: {w.grad.tolist()}")


if __name__ == "__main__":
    main()
