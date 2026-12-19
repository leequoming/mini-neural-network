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

    __hash__ = None 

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
            raise ValueError("Du lieu Tensor khong duoc chua NaN hoac Inf.")
        
        self._data: FloatArray = arr
        self._grad: FloatArray = np.zeros_like(arr, dtype=self.DEFAULT_DTYPE)
        self._require_grad: bool = bool(requires_grad)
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






























































