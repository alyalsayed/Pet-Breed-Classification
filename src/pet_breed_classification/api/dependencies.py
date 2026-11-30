"""
State management and dependencies for the Pet Breed Classification API.
"""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
import torch

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.models.architecture import build_model, get_device
from pet_breed_classification.registry.resolver import resolve_model_artifacts


def load_api_state(
    checkpoint_dir: Path | None = None,
    backbone_name: str = "resnet50",
    model_name: str = config.MLFLOW_REGISTERED_MODEL_NAME,
    alias: str = "production",
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Load model, weights, transforms, and calibration parameters once at startup.

    Resolves artifacts from the MLflow Model Registry (@production alias) and caches
    them locally for low-latency startup, with automatic graceful fallback to local
    checkpoints for offline development and testing.
    """
    device = get_device()
    artifacts = resolve_model_artifacts(
        checkpoint_dir=checkpoint_dir,
        model_name=model_name,
        alias=alias,
        backbone_name=backbone_name,
        cache_dir=cache_dir,
    )

    model = build_model(backbone_name, pretrained=False).to(device)
    state_dict = torch.load(artifacts.weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    transform = features.get_eval_transform()

    return {
        "model": model,
        "device": device,
        "transform": transform,
        "index_to_breed": artifacts.index_to_breed,
        "breed_to_species": artifacts.breed_to_species,
        "temperature": artifacts.temperature,
        "threshold": artifacts.threshold,
        "model_version": artifacts.model_version,
        "num_classes": len(artifacts.index_to_breed) or config.NUM_CLASSES,
        "checkpoint_dir": artifacts.checkpoint_dir,
        "source": artifacts.source,
    }


def get_app_state(app_instance: FastAPI | None = None) -> Any:
    """Retrieve state from a FastAPI instance (or default app), initializing if needed."""
    if app_instance is None:
        from pet_breed_classification.api.app import app as default_app
        app_instance = default_app

    if not hasattr(app_instance.state, "model") or app_instance.state.model is None:
        state_dict = load_api_state()
        for key, val in state_dict.items():
            setattr(app_instance.state, key, val)
    return app_instance.state


def get_api_state(request: Request) -> Any:
    """FastAPI route dependency to retrieve state from the active request."""
    return get_app_state(request.app)
