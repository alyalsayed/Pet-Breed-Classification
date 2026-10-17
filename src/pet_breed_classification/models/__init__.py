"""
Models package for Pet Breed Classification.

Submodules:
- architecture: Backbone setup, classifier heads, device selection
- checkpoint: Checkpoint saving and loading utilities
"""

from .architecture import (
    build_model,
    get_device,
)
from .checkpoint import (
    load_checkpoint,
    save_checkpoint,
)

__all__ = [
    "build_model",
    "get_device",
    "load_checkpoint",
    "save_checkpoint",
]
