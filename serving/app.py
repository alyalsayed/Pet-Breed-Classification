"""
FastAPI application for Pet Breed Classification inference service.

Endpoints:
    POST /predict - Multipart image upload, returns calibrated prediction with abstention.
    GET  /health  - Health check returning service status, model version, and class count.

Follows the requirements in plan.md:
    - Preprocessing parity with training evaluation
    - Input validation rejecting non-image, corrupt, or oversized files (HTTP 422)
    - Automatic conversion of RGBA (4-channel), Grayscale, and CMYK images to RGB (HTTP 200)
    - Abstention decision ("uncertain") when calibrated confidence < threshold
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from pet_breed_classification import config, features
from pet_breed_classification.helpers.checkpoint import load_checkpoint
from pet_breed_classification.helpers.model import build_model, get_device
from pet_breed_classification.manifest import load_index_to_breed
from pet_breed_classification.predict import (
    default_checkpoint_dir,
    load_breed_to_species,
    load_calibration_params,
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class Top3Item(BaseModel):
    breed: str = Field(..., description="Pet breed name")
    confidence: float = Field(..., description="Calibrated confidence score [0, 1]")


class PredictResponse(BaseModel):
    breed: str = Field(..., description="Top predicted breed")
    species: str = Field(..., description="Species: 'cat' or 'dog'")
    confidence: float = Field(..., description="Calibrated confidence score of top prediction")
    top_3: list[Top3Item] = Field(..., description="Top 3 predicted breeds with confidences")
    decision: str = Field(..., description="'accepted' or 'uncertain' (abstained)")
    model_version: str = Field(..., description="Model version string, e.g. 'v1'")
    logits: list[float] | None = Field(
        default=None,
        description="Raw model logits before temperature scaling (included when return_logits=True)",
    )


class HealthResponse(BaseModel):
    status: str = Field(default="healthy", description="Service health status")
    model_version: str = Field(..., description="Active model version")
    num_classes: int = Field(..., description="Number of supported pet breed classes")


# ---------------------------------------------------------------------------
# State & Lifecycle
# ---------------------------------------------------------------------------

def load_app_state(
    checkpoint_dir: Path | None = None,
    backbone_name: str = "resnet50",
) -> dict[str, Any]:
    """Load model, weights, transforms, and calibration parameters."""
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


def get_state(app_instance: FastAPI) -> Any:
    """Retrieve or lazily initialize application state."""
    if not hasattr(app_instance.state, "model") or app_instance.state.model is None:
        state_dict = load_app_state()
        for key, val in state_dict.items():
            setattr(app_instance.state, key, val)
    return app_instance.state


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Lifespan context manager for eager model loading at startup."""
    state_dict = load_app_state()
    for key, val in state_dict.items():
        setattr(app_instance.state, key, val)
    yield


app = FastAPI(
    title="Pet Breed Classification API",
    description="Calibrated pet breed classification with abstention",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health():
    """Healthcheck endpoint reporting service status, active model version, and class count."""
    state = get_state(app)
    return HealthResponse(
        status="healthy",
        model_version=state.model_version,
        num_classes=state.num_classes,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    response_model_exclude_none=True,
    status_code=status.HTTP_200_OK,
)
async def predict(
    file: UploadFile = File(..., description="Pet image file (JPEG, PNG, WEBP, etc.)"),
    return_logits: bool = Query(
        default=False,
        description="Include raw pre-softmax logits in response (for parity verification)",
    ),
):
    """Classify pet breed from uploaded image with temperature scaling and calibrated abstention."""
    # 1. Check content-type header if explicitly not an image
    if file.content_type and not (
        file.content_type.startswith("image/")
        or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported file MIME type '{file.content_type}'. Must be an image.",
        )

    # 2. Read bytes and enforce size limits
    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Failed to read uploaded file: {exc}",
        )

    if not contents or len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(contents) > config.MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"File size ({len(contents)} bytes) exceeds maximum allowed limit "
                f"of {config.MAX_IMAGE_SIZE_BYTES} bytes."
            ),
        )

    # 3. Decode image and force RGB conversion (handles RGBA 4-channel PNGs, Grayscale, CMYK)
    try:
        image = features.load_image_from_bytes(contents)
        if image.width < 1 or image.height < 1:
            raise ValueError("Invalid image dimensions.")
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded file is not a valid or readable image.",
        )

    # 4. Inference with preprocessing parity
    state = get_state(app)
    image_tensor = state.transform(image).unsqueeze(0).to(state.device)

    with torch.no_grad():
        raw_logits = state.model(image_tensor)
        # Temperature scaling
        scaled_logits = raw_logits / max(state.temperature, 1e-6)
        probs = torch.softmax(scaled_logits, dim=1)

        k = min(3, probs.size(1))
        topk_probs, topk_indices = torch.topk(probs, k=k, dim=1)

        topk_probs = topk_probs[0].cpu().tolist()
        topk_indices = topk_indices[0].cpu().tolist()

    predicted_idx = topk_indices[0]
    predicted_breed = state.index_to_breed[predicted_idx]
    confidence = topk_probs[0]
    species = state.breed_to_species.get(predicted_breed, "unknown")

    top_3 = [
        Top3Item(breed=state.index_to_breed[idx], confidence=round(prob, 4))
        for idx, prob in zip(topk_indices, topk_probs)
    ]

    decision = "uncertain" if confidence < state.threshold else "accepted"
    logits_list = raw_logits[0].cpu().tolist() if return_logits else None

    return PredictResponse(
        breed=predicted_breed,
        species=species,
        confidence=round(confidence, 4),
        top_3=top_3,
        decision=decision,
        model_version=state.model_version,
        logits=logits_list,
    )
