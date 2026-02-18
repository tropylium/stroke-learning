"""Inverse rendering training module."""

from .cnn import StrokeCNN, StrokeCNNConfig
from .setup import (
    evaluate,
    load_checkpoint,
    setup_dataset,
    setup_model,
    setup_stroke,
    train_epoch,
)

__all__ = [
    "StrokeCNN",
    "StrokeCNNConfig",
    "setup_stroke",
    "setup_dataset",
    "setup_model",
    "load_checkpoint",
    "train_epoch",
    "evaluate",
]
