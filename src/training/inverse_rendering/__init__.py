"""Inverse rendering training module."""

from .cnn import StrokeCNN, StrokeCNNConfig
from .dataset import create_train_test_split, generate_stroke_dataset

__all__ = [
    "StrokeCNN",
    "StrokeCNNConfig",
    "generate_stroke_dataset",
    "create_train_test_split",
]
