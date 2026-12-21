# Quang Minh
"""simple Autograd Tensor using numpy"""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType
from typing import ClassVar, Final, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_nn.errors import ShapeMismatchError

FloatArray = NDArray[np.float64]

def _unbroadcast(grad: FloatArray, target_shape: tuple[int, ...]) -> FloatArray:
    """Reduce gradient dim from shape after broadcasting to target_shape"""
    if target_shape == ():
        return np.asarray(grad.sum(), dtype=np.float64)

    result: FloatArray = grad
    while result.ndim > len(target_shape):
        result = np.asarray(result.sum(axis=0), dtype=np.float64)

    for axis, dim in enumerate(target_shape):
        if dim == 1 and result.shape[axis] != 1:
            result = np.asarray(result.sum(axis=axis, keepdims=True), dtype=np.float64)

    return result

class NoGrad:
    """Context manager"""
    def __init__(self) -> None:
        self._previous_state: bool = True

    def __enter__(self) -> Self:
        self._previous_state = Tensor.is_grad_enabled()
        Tensor._set_grad_enabled(False)
        return self

    def __exit__(
        self, 
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        Tensor._set_grad_enabled(self._previous_state)

class Tensor:
    """pack float64 arr w gradient and DAG for Autograd"""
    DEFAULT_DTYPE: Final[type[np.float64]] = np.float64
    _grad_enabled: ClassVar[bool] = True
    _created_count: ClassVar[int] = 0

    __hash__: ClassVar[None] = None  # type: ignore[assignment]
    __array_ufunc__: ClassVar[None] = None

    def __init__(
        self,
        data: ArrayLike,
        *, 
        requires_grad: bool = False,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        arr = np.array(data, dtype=self.DEFAULT_DTYPE, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Tensor shouldn't have NaN or Inf.")
        
        self._data: FloatArray = arr
        self._grad: FloatArray = np.zeros_like(arr, dtype=self.DEFAULT_DTYPE)
        self._requires_grad: bool = bool(requires_grad)
        self._prev: tuple[Tensor, ...] = _children
        self._op: str = _op
        self._backward: Callable[[], None] = lambda: None

        Tensor._created_count += 1

    @classmethod
    def zeros(cls, shape: tuple[int, ...], *, requires_grad: bool = False) -> Self:
        return cls(np.zeros(shape, dtype=cls.DEFAULT_DTYPE), requires_grad=requires_grad)

    @classmethod
    def ones(cls, shape: tuple[int, ...], *, requires_grad: bool = False) -> Self:
        return cls(np.ones(shape, dtype=cls.DEFAULT_DTYPE), requires_grad=requires_grad)

    @classmethod
    def from_array(cls, arr: ArrayLike, *, requires_grad: bool = False) -> Self:
        return cls(arr, requires_grad=requires_grad)

    @classmethod
    def is_grad_enabled(cls) -> bool:
        return cls._grad_enabled

    @classmethod
    def _set_grad_enabled(cls, enabled: bool) -> None:
        cls._grad_enabled = enabled

    @classmethod
    def created_count(cls) -> int:
        return cls._created_count

    @property
    def data(self) -> FloatArray:
        return self._data.copy()

    @property
    def grad(self) -> FloatArray:
        return self._grad.copy()

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def size(self) -> int:
        return self._data.size

    @property
    def op(self) -> str:
        return self._op

    def zero_grad(self) -> None:
        self._grad.fill(0.0)

    def item(self) -> float:
        """take float if Tensor only have 1 element"""
        if self._data.size != 1:
            raise ValueError(f"only take item() for Tensor with 1 element, take shape {self.shape}.")
        return float(self._data.reshape(()))

    @staticmethod
    def _ensure_tensor(value: Tensor | ArrayLike) -> Tensor:
        return value if isinstance(value, Tensor) else Tensor(value, requires_grad=False)

    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        try:
            result_data = self._data + rhs._data
        except ValueError as exc:
            raise ShapeMismatchError(
                f"can't add with shape {self.shape} and {rhs.shape}."
            ) from exc
        track = Tensor._grad_enabled and (self._requires_grad or rhs._requires_grad)
        out = Tensor(
            result_data,
            requires_grad=track,
            _children=(self, rhs) if track else (),
            _op="+" if track else "",
        )

        if track:
            def _backward() -> None:
                if self._requires_grad:
                    self._grad += _unbroadcast(out._grad, self._data.shape)
                if rhs._requires_grad:
                    rhs._grad += _unbroadcast(out._grad, rhs._data.shape)
            out._backward = _backward
        return out

    def __radd__(self, other: ArrayLike) -> Tensor:
        return self + other

    def __neg__(self) -> Tensor:
        track = Tensor._grad_enabled and self._requires_grad
        out = Tensor(
            -self._data,
            requires_grad=track,
            _children=(self,) if track else (),
            _op="neg" if track else "",
        )

        if track:
            def _backward() -> None:
                if self._requires_grad:
                    self._grad -= out._grad

            out._backward = _backward
        return out

    def __sub__(self, other: Tensor | ArrayLike) -> Tensor:
        return self + (-self._ensure_tensor(other))

    def __rsub__(self, other: ArrayLike) -> Tensor:
        return self._ensure_tensor(other) + (-self)

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        try:
            result_data = self._data * rhs._data
        except ValueError as exc:
            raise ShapeMismatchError(
                f"can't multiply with shape {self.shape} and {rhs.shape}."
            ) from exc
        track = Tensor._grad_enabled and (self._requires_grad or rhs._requires_grad)
        out = Tensor(
            result_data,
            requires_grad=track,
            _children=(self, rhs) if track else (),
            _op="*" if track else "",
        )

        if track:
            def _backward() -> None:
                if self._requires_grad:
                    self._grad += _unbroadcast(out._grad * rhs._data, self._data.shape)
                if rhs._requires_grad:
                    rhs._grad += _unbroadcast(out._grad * self._data, rhs._data.shape)

            out._backward = _backward
        return out

    def __rmul__(self, other: ArrayLike) -> Tensor:
        return self * other

    def __pow__(self, exponent: float) -> Tensor:
        track = Tensor._grad_enabled and self._requires_grad
        out = Tensor(
            np.power(self._data, exponent),
            requires_grad=track,
            _children=(self,) if track else (),
            _op=f"**{exponent}" if track else "",
        )

        if track:
            def _backward() -> None:
                if self._requires_grad:
                    if exponent == 0:
                        return
                    local_grad = exponent * np.power(self._data, exponent - 1)
                    self._grad += out._grad * local_grad

            out._backward = _backward
        return out

    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        if self._data.ndim == 0 or rhs._data.ndim == 0:
            raise ShapeMismatchError("matrix mul (@) doesn't support 0 dim Tensor.")
        try:
            result_data = np.asarray(self._data @ rhs._data, dtype=self.DEFAULT_DTYPE)
        except ValueError as exc:
            raise ShapeMismatchError(
                f"can't matrix mul with shape {self.shape} and {rhs.shape}."
            ) from exc

        track = Tensor._grad_enabled and (self._requires_grad or rhs._requires_grad)
        out = Tensor(
            result_data,
            requires_grad=track,
            _children=(self, rhs) if track else (),
            _op="@" if track else "",
        )

        if track:
            def _backward() -> None:
                a = self._data
                b = rhs._data
                g = out._grad

                if a.ndim == 1 and b.ndim == 1:
                    grad_a = g * b
                    grad_b = g * a
                elif a.ndim >= 2 and b.ndim == 1:
                    grad_a = np.einsum("...i,j->...ij", g, b)
                    grad_b = np.einsum("...ij,...i->...j", a, g)
                elif a.ndim == 1 and b.ndim >= 2:
                    grad_a = np.einsum("...ij,...j->...i", b, g)
                    grad_b = np.einsum("i,...j->...ij", a, g)
                else:
                    grad_a = g @ np.swapaxes(b, -1, -2)
                    grad_b = np.swapaxes(a, -1, -2) @ g

                if self._requires_grad:
                    self._grad += _unbroadcast(np.asarray(grad_a, dtype=np.float64), a.shape)
                if rhs._requires_grad:
                    rhs._grad += _unbroadcast(np.asarray(grad_b, dtype=np.float64), b.shape)

            out._backward = _backward
        return out

    def __rmatmul__(self, other: ArrayLike) -> Tensor:
        return self._ensure_tensor(other) @ self

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """Calc sum and keep gradient graph connected"""
        track = Tensor._grad_enabled and self._requires_grad
        if keepdims:
            out_data = np.asarray(
                self._data.sum(axis=axis, keepdims=True),
                dtype=self.DEFAULT_DTYPE,
            )
        elif axis is None:
            out_data = np.asarray(self._data.sum(), dtype=self.DEFAULT_DTYPE)
        else:
            out_data = np.asarray(self._data.sum(axis=axis), dtype=self.DEFAULT_DTYPE)

        out = Tensor(
            out_data,
            requires_grad=track,
            _children=(self,) if track else (),
            _op="sum" if track else "",
        )

        if track:
            def _backward() -> None:
                if not self._requires_grad:
                    return
                grad = out._grad
                if axis is not None and not keepdims:
                    axes = (axis,) if isinstance(axis, int) else axis
                    normalized = sorted(ax % self._data.ndim for ax in axes)
                    for ax in normalized:
                        grad = np.expand_dims(grad, axis=ax)
                self._grad += np.broadcast_to(grad, self._data.shape)

            out._backward = _backward
        return out


    def mean(self) -> Tensor:
        return self.sum() * (1.0 / self._data.size)

    def relu(self) -> Tensor:
        """activation function ReLU on Tensor"""
        track = Tensor._grad_enabled and self._requires_grad
        out = Tensor(
            np.maximum(0.0, self._data),
            requires_grad=track,
            _children=(self,) if track else (),
            _op="relu" if track else "",
        )

        if track:
            def _backward() -> None:
                if self._requires_grad:
                    self._grad += out._grad * (self._data > 0.0)

            out._backward = _backward
        return out

    # backward propagation (reverse mode autograd)
    def backward(self, grad: ArrayLike | None = None) -> None:
        """calc gradient for all ancestor node w topo sort"""
        if not self._requires_grad:
            raise RuntimeError("Cant call backward() on Tensor with requires_grad = False")

        if grad is None:
            if self._data.size != 1:
                raise ShapeMismatchError(
                    f"Need explicit grad param when Tensor not scalar (shape = {self.shape})"
                )
            init_grad = np.ones_like(self._data, dtype=self.DEFAULT_DTYPE)
        else:
            init_grad = np.array(grad, dtype=self.DEFAULT_DTYPE, copy=True)
            if not np.all(np.isfinite(init_grad)):
                raise ValueError("grad shouldn't have NaN or Inf.")
            if init_grad.shape != self._data.shape:
                raise ShapeMismatchError(
                    f"Shape of grad {init_grad.shape} don't fit with Tensor {self.shape}"
                )

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build_topo(node: Tensor) -> None:
            node_id = id(node)
            if node_id not in visited:
                visited.add(node_id)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        for node in topo:
            if node._prev:
                node._grad.fill(0.0)

        self._grad += init_grad
        for node in reversed(topo):
            node._backward()

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self.shape}, requires_grad={self._requires_grad}, "
            f"op={self._op!r})"
        )

    def __str__(self) -> str:
        return f"Tensor({self._data}, requires_grad={self._requires_grad})"

