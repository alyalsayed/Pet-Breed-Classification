"""
Tests for the FastAPI serving endpoints and input validation.

Validates the requirements from plan.md:
    - /health endpoint returns status, model_version, num_classes
    - /predict rejects non-image / corrupt / empty / oversized files with HTTP 422 (never 500)
    - /predict accepts and cleanly converts 4-channel PNG (RGBA) images to RGB with HTTP 200
    - Output schema matches {breed, species, confidence, top_3, decision, model_version}
"""

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from pet_breed_classification import config
from pet_breed_classification.api.app import app, create_app
from pet_breed_classification.data.manifest import load_split_records


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def sample_image_bytes() -> bytes:
    try:
        records = load_split_records("test")
        sample_path = Path(records[0]["path"])
        return sample_path.read_bytes()
    except Exception:
        # Fallback to generating a synthetic valid JPEG
        img = Image.new("RGB", (224, 224), color=(150, 100, 50))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Health Endpoint Tests
# ---------------------------------------------------------------------------

def test_health_endpoint(client: TestClient):
    """GET /health must return status=healthy, model_version=v1, num_classes=37."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_version"] == config.MODEL_VERSION
    assert data["num_classes"] == config.NUM_CLASSES


def test_create_app_factory():
    """Verify create_app() factory creates an independent, functional FastAPI app instance."""
    custom_app = create_app()
    with TestClient(custom_app) as custom_client:
        response = custom_client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"



# ---------------------------------------------------------------------------
# Prediction Endpoint & Schema Tests
# ---------------------------------------------------------------------------

def test_predict_valid_image(client: TestClient, sample_image_bytes: bytes):
    """POST /predict on valid image returns 200 with full schema."""
    response = client.post(
        "/predict",
        files={"file": ("test.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()

    assert "breed" in data and isinstance(data["breed"], str)
    assert "species" in data and data["species"] in ("cat", "dog", "unknown")
    assert "confidence" in data and 0.0 <= data["confidence"] <= 1.0
    assert "top_3" in data and len(data["top_3"]) <= 3
    assert "decision" in data and data["decision"] in ("accepted", "uncertain")
    assert data["model_version"] == config.MODEL_VERSION

    # By default, raw logits are omitted
    assert "logits" not in data


def test_predict_rgba_png_converts_to_rgb(client: TestClient):
    """RGBA (4-channel) PNG images must be converted to RGB and return 200 (never 500)."""
    rgba_image = Image.new("RGBA", (224, 224), color=(255, 0, 0, 128))
    buf = io.BytesIO()
    rgba_image.save(buf, format="PNG")
    rgba_bytes = buf.getvalue()

    response = client.post(
        "/predict",
        files={"file": ("test_rgba.png", rgba_bytes, "image/png")},
    )
    assert response.status_code == 200, f"Failed on RGBA PNG: {response.text}"
    data = response.json()
    assert "breed" in data
    assert data["decision"] in ("accepted", "uncertain")


def test_predict_grayscale_image(client: TestClient):
    """1-channel grayscale image must convert to RGB and return 200."""
    gray_image = Image.new("L", (224, 224), color=128)
    buf = io.BytesIO()
    gray_image.save(buf, format="JPEG")
    gray_bytes = buf.getvalue()

    response = client.post(
        "/predict",
        files={"file": ("test_gray.jpg", gray_bytes, "image/jpeg")},
    )
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# Input Validation & Error Handling Tests (Must return 422, never 500)
# ---------------------------------------------------------------------------

def test_predict_rejects_non_image(client: TestClient):
    """Non-image files must be rejected with 422 Unprocessable Entity."""
    text_content = b"This is a text file, not a pet photo."
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", text_content, "text/plain")},
    )
    assert response.status_code == 422
    assert "not an image" in response.json()["detail"].lower() or "unsupported" in response.json()["detail"].lower()


def test_predict_rejects_corrupted_image_bytes(client: TestClient):
    """Corrupted/unparseable image bytes must be rejected with 422."""
    corrupted_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 20  # Incomplete header
    response = client.post(
        "/predict",
        files={"file": ("corrupt.jpg", corrupted_bytes, "image/jpeg")},
    )
    assert response.status_code == 422


def test_predict_rejects_empty_file(client: TestClient):
    """Empty files (0 bytes) must return 422."""
    response = client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 422
    assert "empty" in response.json()["detail"].lower()


def test_predict_rejects_oversized_file(client: TestClient, monkeypatch):
    """Files exceeding maximum allowed size must return 422."""
    # Temporarily set small limit for test efficiency
    monkeypatch.setattr(config, "MAX_IMAGE_SIZE_BYTES", 100)
    fake_large_payload = b"\x00" * 150

    response = client.post(
        "/predict",
        files={"file": ("large.jpg", fake_large_payload, "image/jpeg")},
    )
    assert response.status_code == 422
    assert "exceeds" in response.json()["detail"].lower()


def test_load_api_state_onnx_fallback_when_pt_missing(tmp_path: Path):
    """When .pt weights are absent and <backbone>_best.onnx exists, load_api_state uses ORT CPU."""
    import shutil
    from pet_breed_classification.api.dependencies import _OnnxRuntimeModelWrapper, load_api_state
    from pet_breed_classification.inference.predictor import predict_single_image

    onnx_src = Path("models/resnet50_best.onnx")
    if onnx_src.exists():
        shutil.copy2(onnx_src, tmp_path / "resnet50_best.onnx")
    else:
        import torch
        import torch.nn as nn

        class _TinyOnnxNet(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.linspace(-1.0, 2.0, steps=config.NUM_CLASSES).unsqueeze(0).expand(x.shape[0], -1)

        torch.onnx.export(
            _TinyOnnxNet(),
            torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE),
            str(tmp_path / "resnet50_best.onnx"),
            input_names=["input"],
            output_names=["logits"],
            dynamo=False,
        )

    state = load_api_state(checkpoint_dir=tmp_path, backbone_name="resnet50")
    assert isinstance(state["model"], _OnnxRuntimeModelWrapper)
    assert state["source"].endswith("_onnx")

    img = Image.new("RGB", (224, 224), color=(120, 80, 40))
    pred = predict_single_image(
        model=state["model"],
        transform=state["transform"],
        image_source=img,
        device=state["device"],
        index_to_breed=state["index_to_breed"],
        breed_to_species=state["breed_to_species"],
        temperature=state["temperature"],
        threshold=state["threshold"],
    )
    assert pred["breed"] in state["index_to_breed"].values()
    assert pred["decision"] in {"accepted", "uncertain"}


def test_load_api_state_onnx_only_mode_uses_numpy_pipeline(tmp_path: Path, monkeypatch):
    """When PET_BREED_ONNX_ONLY=1, load_api_state uses PIL+NumPy preprocessing without MLflow/PyTorch."""
    import shutil
    from pet_breed_classification.api.dependencies import _OnnxRuntimeModelWrapper, load_api_state
    from pet_breed_classification.data.transforms import preprocess_image_numpy
    from pet_breed_classification.inference.predictor import predict_single_image

    onnx_src = Path("models/resnet50_best.onnx")
    if onnx_src.exists():
        shutil.copy2(onnx_src, tmp_path / "resnet50_best.onnx")
    else:
        import torch
        import torch.nn as nn

        class _TinyOnnxNet(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.linspace(-1.0, 2.0, steps=config.NUM_CLASSES).unsqueeze(0).expand(x.shape[0], -1)

        torch.onnx.export(
            _TinyOnnxNet(),
            torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE),
            str(tmp_path / "resnet50_best.onnx"),
            input_names=["input"],
            output_names=["logits"],
            dynamo=False,
        )

    monkeypatch.setenv("PET_BREED_ONNX_ONLY", "1")
    state = load_api_state(checkpoint_dir=tmp_path, backbone_name="resnet50")
    assert isinstance(state["model"], _OnnxRuntimeModelWrapper)
    assert state["transform"] is preprocess_image_numpy
    assert state["source"] == "local_onnx_only"
    assert state["model_version"] == config.MODEL_VERSION

    img = Image.new("RGB", (224, 224), color=(120, 80, 40))
    pred = predict_single_image(
        model=state["model"],
        transform=state["transform"],
        image_source=img,
        device=state["device"],
        index_to_breed=state["index_to_breed"],
        breed_to_species=state["breed_to_species"],
        temperature=state["temperature"],
        threshold=state["threshold"],
    )
    assert pred["breed"] in state["index_to_breed"].values()
    assert pred["decision"] in {"accepted", "uncertain"}
    assert pred["model_version"] == config.MODEL_VERSION
