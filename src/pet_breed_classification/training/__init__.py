"""
Training package for Pet Breed Classification.

Submodules:
- engine: Training and validation loop functions
- metrics: Running meters and accuracy metrics
- train: Training CLI entry point
"""

from .engine import (
    train_one_epoch,
    validate,
)
from .metrics import (
    compute_ece,
    compute_macro_f1,
    compute_top1_accuracy,
)
from .train import main

__all__ = [
    "train_one_epoch",
    "validate",
    "compute_top1_accuracy",
    "compute_macro_f1",
    "compute_ece",
    "main",
]
