"""
State management and dependencies for the Pet Breed Classification API.
"""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_index_to_breed
from pet_breed_classification.inference.predictor import (
    default_checkpoint_dir,
    load_breed_to_species,
    load_calibration_params,
)
from pet_breed_classification.models.architecture import build_model, get_device
from pet_breed_classification.models.checkpoint import load_checkpoint


def load_api_state(
    checkpoint_dir: Path | None = None,
    backbone_name: str = "resnet50",
) -> dict[str, Any]:
    """Load model, weights, transforms, and calibration parameters once at startup."""
    device = get_device()
    checkpoint_dir = checkpoint_dir or default_checkpoint_dir()

    model = build_model(backbone_name).to(device)
    load_checkpoint(model, backbone_name, device, checkpoint_dir=checkpoint_dir)
    model.eval()

    transform = features.get_eval_transform()
    index_to_breed = load_index_to_breed()
    breed_to_species = load_breed_to_species()
    temperature, threshold = load_calibration_params(checkpoint_dir, backbone_name)

    return {
        "model": model,
        "device": device,
        "transform": transform,
        "index_to_breed": index_to_breed,
        "breed_to_species": breed_to_species,
        "temperature": temperature,
        "threshold": threshold,
        "model_version": config.MODEL_VERSION,
        "num_classes": config.NUM_CLASSES,
        "checkpoint_dir": checkpoint_dir,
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
