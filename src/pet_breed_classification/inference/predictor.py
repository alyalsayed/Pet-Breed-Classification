"""
Inference & prediction script with temperature scaling and calibrated abstention.

Loads the trained model and its calibration parameters (temperature and threshold),
runs inference on a target pet image, and produces a calibrated prediction
with an abstention decision ("uncertain" when confidence is below threshold).

Matches the target schema from plan.md:
    {
        "breed": str,
        "species": str,
        "confidence": float,
        "top_3": list[dict],
        "decision": "accepted" | "uncertain",
        "model_version": str,
    }

Run:
    uv run predict
    uv run predict --image data/raw/oxford-iiit-pet/images/Abyssinian_1.jpg
    uv run predict --backbone resnet50 --checkpoint-dir models/candidate_masked-gnu-592
    # or directly:
    uv run python -m pet_breed_classification.predict
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_index_to_breed, load_split_records


def load_calibration_params(
    checkpoint_dir: Path, backbone_name: str
) -> tuple[float, float]:
    """Load temperature and abstention threshold for the backbone.

    Falls back to temperature=1.0 (uncalibrated) and threshold=0.0 (no abstention)
    if calibration results are not found.
    """
    candidates = [
        checkpoint_dir / f"{backbone_name}_best_calibration.json",
        checkpoint_dir / config.CALIBRATION_RESULTS_PATH.name,
        config.CALIBRATION_RESULTS_PATH,
    ]

    for path in candidates:
        if path.exists():
            with path.open() as f:
                data = json.load(f)
            temperature = float(data.get("temperature", config.TEMPERATURE_INIT))
            threshold = float(data.get("threshold", 0.0))
            return temperature, threshold

    return 1.0, 0.0


def load_breed_to_species() -> dict[str, str]:
    """Map breed name to species ("cat" or "dog") from the manifest."""
    if not config.MANIFEST_PATH.exists():
        return {}

    with config.MANIFEST_PATH.open() as f:
        manifest = json.load(f)

    return {record["breed"]: record["species"] for record in manifest}


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def predict_single_image(
    model: Any,
    transform: Any,
    image_source: Path | str | bytes | Any = None,
    device: Any = None,
    index_to_breed: dict[int, str] | None = None,
    breed_to_species: dict[str, str] | None = None,
    temperature: float = 1.0,
    threshold: float = 0.0,
    return_logits: bool = False,
    image_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run model on one image and return calibrated prediction with abstention decision.

    Accepts a file path, string path, raw bytes, BytesIO buffer, or PIL Image.
    Supports both NumPy/ONNX-only inference and PyTorch tensor inference.
    """
    from PIL import Image

    source = image_source if image_source is not None else image_path
    if source is None:
        raise ValueError("Either image_source or image_path must be provided.")

    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    else:
        image = features.load_image(source)

    transformed = transform(image)
    raw_logits_list: list[float] | None = None

    if isinstance(transformed, np.ndarray):
        batch = np.expand_dims(transformed.astype(np.float32), axis=0)
        raw_logits = np.asarray(model(batch), dtype=np.float32)
        scaled_logits = raw_logits / max(temperature, 1e-6)
        probs = _softmax_numpy(scaled_logits)[0]
        k = min(3, probs.shape[0])
        topk_indices = np.argsort(probs)[::-1][:k].tolist()
        topk_probs = [float(probs[idx]) for idx in topk_indices]
        if return_logits:
            raw_logits_list = raw_logits[0].tolist()
    else:
        import torch

        image_tensor = transformed.unsqueeze(0).to(device)
        with torch.no_grad():
            raw_logits = model(image_tensor)
            # Apply temperature scaling before softmax
            scaled_logits = raw_logits / max(temperature, 1e-6)
            probs = torch.softmax(scaled_logits, dim=1)

            k = min(3, probs.size(1))
            topk_probs_t, topk_indices_t = torch.topk(probs, k=k, dim=1)

            topk_probs = topk_probs_t[0].cpu().tolist()
            topk_indices = topk_indices_t[0].cpu().tolist()
            if return_logits:
                raw_logits_list = raw_logits[0].cpu().tolist()

    predicted_idx = topk_indices[0]
    predicted_breed = index_to_breed[predicted_idx]
    confidence = topk_probs[0]
    species = (breed_to_species or {}).get(predicted_breed, "unknown")

    top_3 = [
        {"breed": index_to_breed[idx], "confidence": round(prob, 4)}
        for idx, prob in zip(topk_indices, topk_probs)
    ]

    decision = "uncertain" if confidence < threshold else "accepted"

    result = {
        "breed": predicted_breed,
        "species": species,
        "confidence": round(confidence, 4),
        "top_3": top_3,
        "decision": decision,
        "model_version": config.MODEL_VERSION,
    }
    if return_logits and raw_logits_list is not None:
        result["logits"] = raw_logits_list

    return result


def default_checkpoint_dir() -> Path:
    """Find the default checkpoint directory for local development."""
    return config.CHECKPOINT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to an image file. If omitted, uses the first record from the test split.",
    )
    parser.add_argument(
        "--backbone",
        choices=config.SUPPORTED_BACKBONES,
        default="resnet50",
        help="Backbone architecture to evaluate (default: resnet50).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory holding weights and calibration results.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override temperature scaling factor.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override abstention threshold.",
    )
    args = parser.parse_args()

    from pet_breed_classification.models.architecture import build_model, get_device
    from pet_breed_classification.models.checkpoint import load_checkpoint

    checkpoint_dir = args.checkpoint_dir or default_checkpoint_dir()
    backbone_name = args.backbone

    # Load calibration parameters
    cal_temp, cal_thresh = load_calibration_params(checkpoint_dir, backbone_name)
    temperature = args.temperature if args.temperature is not None else cal_temp
    threshold = args.threshold if args.threshold is not None else cal_thresh

    device = get_device()
    print(f"Using device:        {device}")
    print(f"Model version:       {config.MODEL_VERSION} ({backbone_name})")
    print(f"Checkpoint dir:      {checkpoint_dir}")
    print(f"Temperature:         {temperature:.4f}")
    print(f"Abstention threshold:{threshold:.4f}")

    # Build model & load weights
    model = build_model(backbone_name, pretrained=False).to(device)
    load_checkpoint(model, backbone_name, device, checkpoint_dir=checkpoint_dir)
    model.eval()

    index_to_breed = load_index_to_breed()
    breed_to_species = load_breed_to_species()
    transform = features.get_eval_transform()

    # Determine image path
    true_breed = None
    if args.image:
        image_path = args.image
    else:
        test_records = load_split_records("test")
        sample = test_records[0]
        image_path = Path(sample["path"])
        true_breed = sample.get("breed")
        print(f"\nNo --image provided; using sample from test split: {sample['image_id']}")

    result = predict_single_image(
        model=model,
        transform=transform,
        image_path=image_path,
        device=device,
        index_to_breed=index_to_breed,
        breed_to_species=breed_to_species,
        temperature=temperature,
        threshold=threshold,
    )

    print("\n--- Prediction Output ---")
    print(f"Image:           {image_path}")
    if true_breed:
        print(f"True breed:      {true_breed}")
    print(f"Predicted breed: {result['breed']} ({result['species']})")
    print(f"Confidence:      {result['confidence']:.4f}")
    print(f"Decision:        {result['decision'].upper()}")
    print("Top 3:")
    for rank, entry in enumerate(result["top_3"], 1):
        print(f"  {rank}. {entry['breed']:<25} : {entry['confidence']:.4f}")

    if true_breed:
        is_correct = result["breed"] == true_breed
        print(f"Classification:  {'CORRECT' if is_correct else 'WRONG'}")


if __name__ == "__main__":
    main()