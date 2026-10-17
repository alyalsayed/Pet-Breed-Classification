"""
Registry package for Pet Breed Classification.

Submodules:
- register: MLflow model registration and promotion to production
- artifacts: Attaching serving artifacts and parameters to MLflow runs
"""

from .artifacts import (
    attach_serving_artifacts,
    main as attach_artifacts_main,
)
from .register import (
    main as register_main,
    promote_to_production,
    register_model,
)

__all__ = [
    "attach_serving_artifacts",
    "attach_artifacts_main",
    "register_model",
    "promote_to_production",
    "register_main",
]
