"""
Preprocessing parity test: verifies that training-pipeline and HTTP API logits
agree within 1e-4.

This is the #1 silent-failure point in production ML: if training and serving
apply slightly different resizing, normalization, or color-channel ordering,
accuracy degrades silently without throwing an exception.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from pet_breed_classification.api.app import app, create_app
from pet_breed_classification.api.dependencies import get_app_state as get_state
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_split_records

NUM_PARITY_TEST_IMAGES = 20
PARITY_TOLERANCE = 1e-4

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def sample_test_records() -> list[dict]:
    try:
        records = load_split_records("test")
        return records[:NUM_PARITY_TEST_IMAGES]
    except Exception:
        pytest.skip("Manifest not found or test records unavailable")


def test_train_vs_serve_logit_parity(client: TestClient, sample_test_records: list[dict]):
    """Verify that training-pipeline and API-path logits agree within 1e-4 on sample images."""
    state = get_state(app)
    model = state.model
    device = state.device
    transform = features.get_eval_transform()

    for record in sample_test_records:
        image_path = Path(record["path"])
        assert image_path.exists(), f"Test image {image_path} does not exist"

        # 1. Training-pipeline path (file -> PIL RGB -> eval transform -> model)
        training_image = features.load_image(image_path)
        training_tensor = transform(training_image).unsqueeze(0).to(device)

        with torch.no_grad():
            training_logits = model(training_tensor)[0].cpu().numpy()

        # 2. HTTP API path (raw bytes -> multipart upload -> /predict endpoint)
        with image_path.open("rb") as f:
            image_bytes = f.read()

        response = client.post(
            "/predict?return_logits=true",
            files={"file": (image_path.name, image_bytes, "image/jpeg")},
        )

        assert response.status_code == 200, f"API failed on {image_path}: {response.text}"
        data = response.json()
        assert "logits" in data, "API response missing logits field"

        api_logits = np.array(data["logits"], dtype=np.float32)

        # 3. Assert parity within 1e-4
        max_diff = float(np.max(np.abs(training_logits - api_logits)))
        assert max_diff < PARITY_TOLERANCE, (
            f"Train/serve parity violated on {image_path.name}: "
            f"max logit diff = {max_diff:.6e} (tolerance = {PARITY_TOLERANCE})"
        )


def test_train_vs_serve_prediction_agreement(client: TestClient, sample_test_records: list[dict]):
    """Verify that predicted breed and decision match exactly between training and API paths."""
    state = get_state(app)
    model = state.model
    device = state.device
    transform = features.get_eval_transform()
    temperature = state.temperature
    threshold = state.threshold
    index_to_breed = state.index_to_breed

    for record in sample_test_records[:5]:
        image_path = Path(record["path"])

        # Training path prediction
        training_image = features.load_image(image_path)
        training_tensor = transform(training_image).unsqueeze(0).to(device)
        with torch.no_grad():
            raw_logits = model(training_tensor)
            scaled = raw_logits / max(temperature, 1e-6)
            probs = torch.softmax(scaled, dim=1)
            conf, pred_idx = torch.max(probs, dim=1)

        expected_breed = index_to_breed[pred_idx.item()]
        expected_decision = "uncertain" if conf.item() < threshold else "accepted"

        # API path prediction
        with image_path.open("rb") as f:
            response = client.post(
                "/predict",
                files={"file": (image_path.name, f.read(), "image/jpeg")},
            )

        assert response.status_code == 200
        res = response.json()

        assert res["breed"] == expected_breed
        assert res["decision"] == expected_decision
        assert abs(res["confidence"] - float(conf.item())) < 1e-3
