"""Stroke rendering training module."""

from .cnn import StrokeCNN, StrokeCNNConfig
from .setup import setup_dataset, setup_model, setup_stroke

__all__ = [
    "StrokeCNN",
    "StrokeCNNConfig",
    "setup_stroke",
    "setup_dataset",
    "setup_model",
]
