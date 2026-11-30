"""Locust load test for the Pet Breed Classification FastAPI service."""

from __future__ import annotations

import io
from pathlib import Path
import random

from locust import HttpUser, between, task
from PIL import Image


def _load_sample_images(limit: int = 20) -> list[tuple[str, bytes]]:
    """Load sample JPEG bytes from the dataset, or generate a synthetic fallback."""
    images_dir = Path("data/raw/oxford-iiit-pet/images")
    samples: list[tuple[str, bytes]] = []
    if images_dir.exists():
        for path in sorted(images_dir.glob("*.jpg"))[:limit]:
            samples.append((path.name, path.read_bytes()))

    if not samples:
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), color=(120, 90, 60)).save(buf, format="JPEG")
        samples.append(("synthetic.jpg", buf.getvalue()))
    return samples


SAMPLE_IMAGES = _load_sample_images()


class PetBreedApiUser(HttpUser):
    """Simulated client sending healthchecks and pet image predictions."""

    wait_time = between(0.1, 0.5)

    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="/health")

    @task(5)
    def predict(self) -> None:
        filename, payload = random.choice(SAMPLE_IMAGES)
        self.client.post(
            "/predict",
            files={"file": (filename, payload, "image/jpeg")},
            name="/predict",
        )
