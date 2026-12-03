"""
FastAPI route handlers for Pet Breed Classification.
"""

import io
import time

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from PIL import Image

from pet_breed_classification import config
from pet_breed_classification.api.dependencies import get_api_state
from pet_breed_classification.api.metrics import record_request_metrics, render_metrics
from pet_breed_classification.api.schemas import HealthResponse, PredictResponse
from pet_breed_classification.inference.predictor import predict_single_image

router = APIRouter()


@router.get("/metrics")
async def metrics() -> Response:
    """Expose Prometheus metrics (request counts, latency, abstention rate, drift gauges)."""
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)


@router.get("/health", response_model=HealthResponse)
async def health(state=Depends(get_api_state)):
    """Healthcheck endpoint returning service status, active model version, and class count."""
    t0 = time.perf_counter()
    resp = HealthResponse(
        status="healthy",
        model_version=state.model_version,
        num_classes=state.num_classes,
    )
    record_request_metrics(
        "/health", 200, time.perf_counter() - t0, state.model_version
    )
    return resp


@router.post(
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
    state=Depends(get_api_state),
):
    """Classify pet breed from uploaded image with temperature scaling and calibrated abstention."""
    t0 = time.perf_counter()
    status_code = 200
    decision: str | None = None
    try:
        # 1. Content-type check if explicitly specified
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

        # 3. Decode verification (handles corrupt/malformed files, validates RGBA/Grayscale/CMYK)
        try:
            with Image.open(io.BytesIO(contents)) as img:
                if img.width < 1 or img.height < 1:
                    raise ValueError("Invalid image dimensions.")
                # Converting to RGB verifies decode integrity
                _ = img.convert("RGB")
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Uploaded file is not a valid or readable image.",
            )

        # 4. Thin prediction call delegating to predict.py
        result = predict_single_image(
            model=state.model,
            transform=state.transform,
            image_source=contents,
            device=state.device,
            index_to_breed=state.index_to_breed,
            breed_to_species=state.breed_to_species,
            temperature=state.temperature,
            threshold=state.threshold,
            return_logits=return_logits,
        )
        decision = result.get("decision")
        return PredictResponse(**result)
    except HTTPException as exc:
        status_code = exc.status_code
        raise
    finally:
        record_request_metrics(
            "/predict",
            status_code,
            time.perf_counter() - t0,
            state.model_version,
            decision=decision,
        )
