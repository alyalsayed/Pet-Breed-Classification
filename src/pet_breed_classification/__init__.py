"""
Pet Breed Classification package.

Modular architecture:
- config: Central configuration constants and paths
- data: Dataset ingestion, splits, manifests, corruptions, dataloaders, and transforms
- models: Model architectures, backbone creation, and checkpoint management
- training: Training/evaluation loops and metrics computation
- evaluation: Model calibration (temperature scaling), selective classification, and confusion analysis
- inference: Predictor functions, prediction schemas, and serving artifact handling
- registry: MLflow Model Registry integration and artifact logging
- api: FastAPI web service for online inference and health checks
"""

import importlib.util
import os
import sys

from . import config

_ONNX_ONLY = (
    os.environ.get("PET_BREED_ONNX_ONLY", "").strip().lower() in {"1", "true", "yes"}
    or importlib.util.find_spec("torch") is None
)

if not _ONNX_ONLY:
    from . import data
    from . import models
    from . import training
    from . import evaluation
    from . import inference
    from . import registry
    from . import api

    # Backward compatibility aliases for existing scripts and external callers
    features = data.transforms
    manifest = data.manifest
    corruptions = data.corruptions
    train = training.train
    calibrate = evaluation.calibrate
    predict = inference.predictor
    attach_artifacts = registry.artifacts
    register_model = registry.register

    # Expose backward compatibility helpers package
    import types

    helpers = types.ModuleType("pet_breed_classification.helpers")
    helpers.checkpoint = models.checkpoint
    helpers.model = models.architecture
    helpers.dataset = data.dataset
    helpers.engine = training.engine
    helpers.metrics = training.metrics
    helpers.calibration = evaluation.calibration
    helpers.selective = evaluation.selective
    helpers.confusion = evaluation.confusion
    helpers.corruption_effects = evaluation.robustness
    helpers.serving_artifacts = inference.artifacts
    sys.modules["pet_breed_classification.helpers"] = helpers
    sys.modules["pet_breed_classification.helpers.checkpoint"] = models.checkpoint
    sys.modules["pet_breed_classification.helpers.model"] = models.architecture
    sys.modules["pet_breed_classification.helpers.dataset"] = data.dataset
    sys.modules["pet_breed_classification.helpers.engine"] = training.engine
    sys.modules["pet_breed_classification.helpers.metrics"] = training.metrics
    sys.modules["pet_breed_classification.helpers.calibration"] = evaluation.calibration
    sys.modules["pet_breed_classification.helpers.selective"] = evaluation.selective
    sys.modules["pet_breed_classification.helpers.confusion"] = evaluation.confusion
    sys.modules["pet_breed_classification.helpers.corruption_effects"] = evaluation.robustness
    sys.modules["pet_breed_classification.helpers.serving_artifacts"] = inference.artifacts
