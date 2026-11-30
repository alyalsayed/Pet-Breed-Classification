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
    evaluate_quality_gate,
    get_production_model_version,
    main as register_main,
    promote_to_production,
    register_model,
    rollback_production,
)
from .resolver import (
    ResolvedModelArtifacts,
    resolve_model_artifacts,
)

__all__ = [
    "attach_serving_artifacts",
    "attach_artifacts_main",
    "register_model",
    "get_production_model_version",
    "evaluate_quality_gate",
    "promote_to_production",
    "rollback_production",
    "register_main",
    "resolve_model_artifacts",
    "ResolvedModelArtifacts",
]
