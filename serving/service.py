"""BentoML batchable serving service for Pet Breed Classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bentoml
from PIL import Image
import torch

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_index_to_breed
from pet_breed_classification.inference.predictor import (
    default_checkpoint_dir,
    load_breed_to_species,
    load_calibration_params,
)
from pet_breed_classification.models.architecture import build_model, get_device
from pet_breed_classification.registry.resolver import resolve_model_artifacts


@bentoml.service(
    name="pet_breed_classifier_service",
    traffic={"timeout": 30},
)
class PetBreedService:
    """Batchable BentoML service wrapping the calibrated PetBreedClassifier."""

    def __init__(self) -> None:
        self.device = get_device()
        self.transform = features.get_eval_transform()
        self._load_from_bento_or_fallback()

    def _load_from_bento_or_fallback(self) -> None:
        """Load model weights and sidecars from BentoML store, or fall back to registry/local."""
        try:
            bento_model = bentoml.models.get("pet_breed_classifier:latest")
            weights_file = Path(bento_model.path) / "weights.pt"
            backbone = (bento_model.info.metadata or {}).get("backbone", "resnet50")
            self.model = build_model(backbone, pretrained=False).to(self.device)
            if weights_file.exists():
                state_dict = torch.load(weights_file, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state_dict)
            else:
                loaded = torch.load(
                    Path(bento_model.path) / "saved_model.pt",
                    map_location=self.device,
                    weights_only=False,
                )
                self.model.load_state_dict(loaded.state_dict())
            self.model.eval()

            custom_objects = getattr(bento_model, "custom_objects", {}) or {}
            raw_idx_map = custom_objects.get("index_to_breed")
            self.index_to_breed = (
                {int(k): v for k, v in raw_idx_map.items()}
                if raw_idx_map
                else load_index_to_breed()
            )
            self.breed_to_species = custom_objects.get("breed_to_species") or load_breed_to_species()
            cal = custom_objects.get("calibration", {})
            if "temperature" in cal and "threshold" in cal:
                self.temperature = float(cal["temperature"])
                self.threshold = float(cal["threshold"])
                self.model_version = str(cal.get("model_version", config.MODEL_VERSION))
            else:
                self.temperature, self.threshold = load_calibration_params(default_checkpoint_dir(), backbone)
                self.model_version = config.MODEL_VERSION
            return
        except Exception:
            pass

        # Fallback for CI or fresh environments without a populated BentoML store
        artifacts = resolve_model_artifacts(backbone_name="resnet50")
        self.model = build_model("resnet50", pretrained=False).to(self.device)
        state_dict = torch.load(artifacts.weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.index_to_breed = artifacts.index_to_breed
        self.breed_to_species = artifacts.breed_to_species
        self.temperature = artifacts.temperature
        self.threshold = artifacts.threshold
        self.model_version = artifacts.model_version

    @bentoml.api
    def health(self) -> dict[str, Any]:
        """Return service health, model version, and class count."""
        return {
            "status": "healthy",
            "model_version": self.model_version,
            "num_classes": len(self.index_to_breed) or config.NUM_CLASSES,
        }

    @bentoml.api(
        batchable=True,
        batch_dim=0,
        max_batch_size=16,
        max_latency_ms=50,
    )
    def predict(self, images: list[Image.Image]) -> list[dict[str, Any]]:
        """Run batched calibrated inference with abstention on a list of PIL images."""
        if not images:
            return []

        tensors = torch.stack([self.transform(img.convert("RGB")) for img in images]).to(self.device)

        with torch.no_grad():
            raw_logits = self.model(tensors)
            scaled_logits = raw_logits / max(self.temperature, 1e-6)
            probs = torch.softmax(scaled_logits, dim=1)

            k = min(3, probs.size(1))
            topk_probs, topk_indices = torch.topk(probs, k=k, dim=1)

        results: list[dict[str, Any]] = []
        for row_probs, row_indices in zip(topk_probs.cpu().tolist(), topk_indices.cpu().tolist()):
            pred_idx = row_indices[0]
            pred_breed = self.index_to_breed[pred_idx]
            confidence = float(row_probs[0])
            species = self.breed_to_species.get(pred_breed, "unknown")

            top_3 = [
                {"breed": self.index_to_breed[idx], "confidence": round(float(prob), 4)}
                for idx, prob in zip(row_indices, row_probs)
            ]
            decision = "uncertain" if confidence < self.threshold else "accepted"
            results.append(
                {
                    "breed": pred_breed,
                    "species": species,
                    "confidence": round(confidence, 4),
                    "top_3": top_3,
                    "decision": decision,
                    "model_version": self.model_version,
                }
            )
        return results
