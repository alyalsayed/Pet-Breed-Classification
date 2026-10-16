"""
Evaluation package for Pet Breed Classification.

Submodules:
- calibration: Temperature scaling, expected calibration error (ECE), reliability diagram data
- selective: Risk-coverage, abstention thresholds, coverage metrics
- confusion: Confusion matrix calculation and analysis
- robustness: Corruption evaluation and dataset corruption generation functions
- calibrate: Calibration script CLI entry point
"""

from .calibrate import main
from .calibration import (
    collect_logits_and_labels,
    confidences_and_correctness,
    ece_at_temperature,
    fit_temperature,
    reliability_diagram_data,
)
from .confusion import (
    build_confusion_matrix,
    most_confused_pairs,
)
from .robustness import (
    CORRUPTION_FUNCTIONS,
    apply_brightness_down,
    apply_brightness_up,
    apply_downscale_upscale,
    apply_gaussian_blur,
    apply_jpeg_compression,
    apply_motion_blur,
)
from .selective import (
    compute_selective_metrics,
    find_threshold_for_target_accuracy,
)

__all__ = [
    "collect_logits_and_labels",
    "confidences_and_correctness",
    "ece_at_temperature",
    "fit_temperature",
    "reliability_diagram_data",
    "compute_selective_metrics",
    "find_threshold_for_target_accuracy",
    "build_confusion_matrix",
    "most_confused_pairs",
    "CORRUPTION_FUNCTIONS",
    "apply_brightness_down",
    "apply_brightness_up",
    "apply_downscale_upscale",
    "apply_gaussian_blur",
    "apply_jpeg_compression",
    "apply_motion_blur",
    "main",
]
