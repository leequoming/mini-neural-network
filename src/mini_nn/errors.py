# Ngoc Khoa
"""Exception hierarchy for the mini_nn package."""

from __future__ import annotations


class NeuralNetError(Exception):
    """Base exception for all mini_nn errors."""


class ShapeMismatchError(NeuralNetError):
    """Raised when array or tensor shapes do not match expectations."""


class SerializationError(NeuralNetError):
    """Raised when saving, loading, or validating JSON config or NPZ weights fails."""


class DatasetError(NeuralNetError):
    """Raised when reading, validating, or splitting dataset files fails."""
