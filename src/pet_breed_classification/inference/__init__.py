"""
Inference package for Pet Breed Classification.

Submodules:
- predictor: Core single/batch inference with calibration and selective abstention
- artifacts: Resolving and loading production checkpoints, thresholds, and metadata
"""

from .artifacts import (
    build_breed_to_species,
    calibration_to_params_and_metrics,
    check_calibration_matches_run,
)
from .predictor import (
    default_checkpoint_dir,
    load_breed_to_species,
    load_calibration_params,
    main,
    predict_single_image,
)

__all__ = [
    "default_checkpoint_dir",
    "load_breed_to_species",
    "load_calibration_params",
    "predict_single_image",
    "main",
    "build_breed_to_species",
    "calibration_to_params_and_metrics",
    "check_calibration_matches_run",
]
