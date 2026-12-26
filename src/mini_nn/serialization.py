# Quang Minh

"""Save/Download JSON config, NPZ weight, Mixin, Context Manager and Factory"""

from __future__ import annotations

import json 
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Any, ClassVar, Literal, Protocol, Self, overload

import numpy as np
from numpy.typing import NDArray

from mini_nn.errors import SerializationError, ShapeMismatchError

FloatArray = NDArray[np.float64]
ParamValue = int | float | str | bool

class AtomicFileWriter:
    """Context manager"""

    @overload
    def __init__(self, target_path: Path, mode: Literal["w"] = "w", encoding: str = "utf-8") -> None: ...

    @overload
    def __init__(self, target_path: Path, mode: Literal["wb"], encoding: None = None) -> None: ...

    def __init__(
        self,
        target_path: Path,
        mode: Literal["w", "wb"] = "w",
        encoding: str | None = "utf-8",
    ) -> None:
        self._target_path = Path(target_path)
        self._mode = mode
        self._encoding = encoding if mode == "w" else None
        self._tmp_path: Path | None = None
        self._file: IO[Any] | None = None

    def __enter__(self) -> IO[Any]:
        self._target_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self._target_path.parent,
            prefix=f".{self._target_path.name}.",
            suffix=".tmp",
        )
        self._tmp_path = Path(tmp_name)
        try:
            self._file = os.fdopen(fd, self._mode, encoding=self._encoding)
        except Exception:
            os.close(fd)
            self._tmp_path.unlink(missing_ok=True)
            raise
        return self._file

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None, 
    ) -> None:
        if self._file is not None:
            self._file.close()
        if self._tmp_path is None:
            return
        if exc_type is None:
            os.replace(self._tmp_path, self._target_path)
        else:
            self._tmp_path.unlink(missing_ok=True)

class JsonSerializableMixin:
    pass

