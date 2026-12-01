"""Shared pytest fixtures for lightweight CI execution without large model weights."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_index_to_breed
from pet_breed_classification.inference.predictor import (
    load_breed_to_species,
    load_calibration_params,
)


class _DeterministicMockClassifier(nn.Module):
    """Lightweight deterministic 37-class classifier for CI serving tests."""

    def __init__(self, num_classes: int = config.NUM_CLASSES) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        base = torch.linspace(
            -1.0, 2.0, steps=self.num_classes, device=x.device, dtype=x.dtype
        )
        # Deterministic shift from input mean so different images stay valid and reproducible
        offset = x.mean(dim=(1, 2, 3)).unsqueeze(1) * 0.05
        return base.unsqueeze(0).expand(batch_size, -1) + offset


@pytest.fixture(autouse=True, scope="session")
def mock_serving_model_when_weights_missing() -> None:
    """Inject a deterministic mock classifier in CI when trained weights are absent."""
    weights_path = config.CHECKPOINT_DIR / "resnet50_best.pt"
    onnx_path = config.CHECKPOINT_DIR / "resnet50_best.onnx"
    if weights_path.exists():
        yield
        return

    mp = pytest.MonkeyPatch()
    index_to_breed = load_index_to_breed()
    breed_to_species = load_breed_to_species()
    temperature, threshold = load_calibration_params(config.CHECKPOINT_DIR, "resnet50")
    mock_model = _DeterministicMockClassifier(
        num_classes=len(index_to_breed) or config.NUM_CLASSES
    )
    mock_model.eval()
    transform = features.get_eval_transform()

    def _mock_load_api_state(**kwargs: Any) -> dict[str, Any]:
        return {
            "model": mock_model,
            "device": torch.device("cpu"),
            "transform": transform,
            "index_to_breed": index_to_breed,
            "breed_to_species": breed_to_species,
            "temperature": temperature,
            "threshold": threshold,
            "model_version": config.MODEL_VERSION,
            "num_classes": len(index_to_breed) or config.NUM_CLASSES,
            "checkpoint_dir": Path("models"),
            "source": "ci_deterministic_mock",
        }

    def _mock_bento_load(self: Any) -> None:
        self.model = mock_model
        self.index_to_breed = index_to_breed
        self.breed_to_species = breed_to_species
        self.temperature = temperature
        self.threshold = threshold
        self.model_version = config.MODEL_VERSION

    import pet_breed_classification.api.app  # noqa: F401
    import pet_breed_classification.api.dependencies as deps_mod
    import serving.service as svc_mod

    app_mod = sys.modules["pet_breed_classification.api.app"]
    bento_cls = getattr(svc_mod.PetBreedService, "inner", svc_mod.PetBreedService)

    if not onnx_path.exists():
        mp.setattr(deps_mod, "load_api_state", _mock_load_api_state)
        mp.setattr(app_mod, "load_api_state", _mock_load_api_state)
    mp.setattr(bento_cls, "_load_from_bento_or_fallback", _mock_bento_load)

    yield
    mp.undo()
