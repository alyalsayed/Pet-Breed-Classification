"""
State management and dependencies for the Pet Breed Classification API.
"""

import importlib.util
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
import numpy as np

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_index_to_breed
from pet_breed_classification.inference.predictor import (
    load_breed_to_species,
    load_calibration_params,
)


class _OnnxRuntimeModelWrapper:
    """Minimal callable wrapper running ONNX Runtime CPU inference.

    Accepts either a NumPy array (pure ONNX-only path) or a PyTorch tensor
    (preserving compatibility with existing PyTorch callers/tests).
    """

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, x: Any) -> Any:
        if isinstance(x, np.ndarray):
            arr = x.astype(np.float32, copy=False)
            return self.session.run(None, {self.input_name: arr})[0]

        import torch

        arr = x.detach().cpu().numpy().astype(np.float32)
        logits = self.session.run(None, {self.input_name: arr})[0]
        return torch.from_numpy(logits)


def _onnx_only_enabled() -> bool:
    env_flag = os.environ.get("PET_BREED_ONNX_ONLY", "").strip().lower()
    if env_flag in {"1", "true", "yes"}:
        return True
    return (
        importlib.util.find_spec("torch") is None
        or importlib.util.find_spec("mlflow") is None
    )


def _find_onnx_path(search_dirs: list[Path], backbone_name: str) -> Path:
    candidates = [d / f"{backbone_name}_best.onnx" for d in search_dirs]
    onnx_path = next((p for p in candidates if p.exists()), None)
    if onnx_path is None:
        raise FileNotFoundError(
            f"ONNX model not found in {[str(p) for p in candidates]}."
        )
    return onnx_path


def load_api_state(
    checkpoint_dir: Path | None = None,
    backbone_name: str = "resnet50",
    model_name: str = config.MLFLOW_REGISTERED_MODEL_NAME,
    alias: str = "production",
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Load model, weights, transforms, and calibration parameters once at startup.

    In ONNX-only mode (when ``PET_BREED_ONNX_ONLY=1`` or ``torch``/``mlflow`` are
    not installed), loads the baked-in ``<backbone>_best.onnx`` + local JSON
    sidecars without MLflow Registry resolution or PyTorch. Otherwise, resolves
    ``@production`` via MLflow (with local fallback) and loads ``.pt`` or ``.onnx``.
    """
    if _onnx_only_enabled():
        target_dir = checkpoint_dir or config.CHECKPOINT_DIR
        onnx_path = _find_onnx_path([target_dir, config.CHECKPOINT_DIR], backbone_name)
        temperature, threshold = load_calibration_params(target_dir, backbone_name)
        index_to_breed = load_index_to_breed()
        breed_to_species = load_breed_to_species()
        return {
            "model": _OnnxRuntimeModelWrapper(onnx_path),
            "device": "cpu",
            "transform": features.preprocess_image_numpy,
            "index_to_breed": index_to_breed,
            "breed_to_species": breed_to_species,
            "temperature": temperature,
            "threshold": threshold,
            "model_version": config.MODEL_VERSION,
            "num_classes": len(index_to_breed) or config.NUM_CLASSES,
            "checkpoint_dir": onnx_path.parent,
            "source": "local_onnx_only",
        }

    import torch

    from pet_breed_classification.models.architecture import build_model, get_device
    from pet_breed_classification.registry.resolver import resolve_model_artifacts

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
        onnx_path = _find_onnx_path(
            [artifacts.checkpoint_dir, config.CHECKPOINT_DIR], backbone_name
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
