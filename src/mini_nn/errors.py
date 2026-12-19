# Ngoc Khoa
"""Exception tree for whole project"""
from __future__ import annotations

class NeuralNetError(Exception):
    """Original exceptions for whole lib"""


class ShapeMismatchError(NeuralNetError):
    """Shape of array/tensor or mismatch weight"""

class SerializationError(NeuralNetError):
    """Error quen save, download or auth json config and NPZ weight"""

class DatasetError(NeuralNetError):
    """Error when read, check or split data"""