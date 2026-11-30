"""Save the resolved production Pet Breed Classifier into the local BentoML model store."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bentoml
import torch

from pet_breed_classification import config
from pet_breed_classification.models.architecture import build_model
from pet_breed_classification.registry.resolver import resolve_model_artifacts


def save_bentoml_model(
    model_name: str = "pet_breed_classifier",
    backbone_name: str = "resnet50",
    checkpoint_dir: Path | None = None,
) -> bentoml.Model:
    """Resolve production model artifacts and save them to the BentoML model store."""
    artifacts = resolve_model_artifacts(
        checkpoint_dir=checkpoint_dir,
        backbone_name=backbone_name,
    )

    model = build_model(backbone_name, pretrained=False)
    state_dict = torch.load(artifacts.weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    custom_objects = {
        "index_to_breed": {str(k): v for k, v in artifacts.index_to_breed.items()},
        "breed_to_species": artifacts.breed_to_species,
        "transform_metadata": artifacts.transform_metadata,
        "calibration": {
            "temperature": artifacts.temperature,
            "threshold": artifacts.threshold,
            "model_version": artifacts.model_version,
            "backbone": backbone_name,
        },
    }

    bento_model = bentoml.pytorch.save_model(
        model_name,
        model,
        signatures={"__call__": {"batchable": True, "batch_dim": 0}},
        custom_objects=custom_objects,
        metadata={
            "backbone": backbone_name,
            "model_version": artifacts.model_version,
            "source": artifacts.source,
            "num_classes": len(artifacts.index_to_breed) or config.NUM_CLASSES,
            "temperature": artifacts.temperature,
            "threshold": artifacts.threshold,
        },
    )
    # Also store safe weights_only=True state_dict alongside the BentoML model
    torch.save(model.state_dict(), Path(bento_model.path) / "weights.pt")
    print(f"Saved BentoML model: {bento_model.tag} (source={artifacts.source})")
    return bento_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="pet_breed_classifier", help="BentoML model name")
    parser.add_argument("--backbone", default="resnet50", choices=config.SUPPORTED_BACKBONES)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    args = parser.parse_args()

    save_bentoml_model(
        model_name=args.name,
        backbone_name=args.backbone,
        checkpoint_dir=args.checkpoint_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
