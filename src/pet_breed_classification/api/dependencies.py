"""
State management and dependencies for the Pet Breed Classification API.
"""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
import numpy as np
import torch

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.models.architecture import build_model, get_device
from pet_breed_classification.registry.resolver import resolve_model_artifacts


class _OnnxRuntimeModelWrapper:
    """Minimal callable wrapper running ONNX Runtime CPU inference with Torch tensor I/O."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        arr = x.detach().cpu().numpy().astype(np.float32)
        logits = self.session.run(None, {self.input_name: arr})[0]
        return torch.from_numpy(logits)


def load_api_state(
    checkpoint_dir: Path | None = None,
    backbone_name: str = "resnet50",
    model_name: str = config.MLFLOW_REGISTERED_MODEL_NAME,
    alias: str = "production",
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Load model, weights, transforms, and calibration parameters once at startup.

    Preserves PyTorch (.pt) serving when weights are present, and falls back to
    ONNX Runtime CPU inference when .pt is absent and <backbone>_best.onnx exists.
    """
    device = get_device()
    artifacts = resolve_model_artifacts(
        checkpoint_dir=checkpoint_dir,
        model_name=model_name,
        alias=alias,
        backbone_name=backbone_name,
        cache_dir=cache_dir,
    )

    source = artifacts.source
    if artifacts.weights_path.exists():
        model: Any = build_model(backbone_name, pretrained=False).to(device)
        state_dict = torch.load(
            artifacts.weights_path, map_location=device, weights_only=True
        )
        model.load_state_dict(state_dict)
        model.eval()
    else:
        onnx_candidates = [
            artifacts.checkpoint_dir / f"{backbone_name}_best.onnx",
            config.CHECKPOINT_DIR / f"{backbone_name}_best.onnx",
        ]
        onnx_path = next((p for p in onnx_candidates if p.exists()), None)
        if onnx_path is None:
            raise FileNotFoundError(
                f"Neither PyTorch weights ({artifacts.weights_path}) nor ONNX model "
                f"({config.CHECKPOINT_DIR / f'{backbone_name}_best.onnx'}) found."
            )
        model = _OnnxRuntimeModelWrapper(onnx_path)
        device = torch.device("cpu")
        source = f"{artifacts.source}_onnx"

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
        "source": source,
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
