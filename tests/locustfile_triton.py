"""Locust load test for NVIDIA Triton Inference Server (TensorRT FP16)."""

from __future__ import annotations

import json
import numpy as np
from locust import HttpUser, between, task


# Pre-generate a normalized FP32 tensor payload (1 x 3 x 224 x 224) for Triton v2 HTTP infer
_SAMPLE_TENSOR = np.random.default_rng(42).standard_normal((1, 3, 224, 224), dtype=np.float32)
_TRITON_PAYLOAD = json.dumps(
    {
        "inputs": [
            {
                "name": "input",
                "shape": [1, 3, 224, 224],
                "datatype": "FP32",
                "data": _SAMPLE_TENSOR.flatten().tolist(),
            }
        ],
        "outputs": [{"name": "logits"}],
    }
)
_HEADERS = {"Content-Type": "application/json"}


class TritonPetBreedUser(HttpUser):
    """Simulated client sending inference requests to Triton's v2 HTTP endpoint."""

    wait_time = between(0.05, 0.2)

    @task(1)
    def health(self) -> None:
        self.client.get("/v2/health/ready", name="/v2/health/ready")

    @task(5)
    def infer(self) -> None:
        self.client.post(
            "/v2/models/pet_breed_trt/infer",
            data=_TRITON_PAYLOAD,
            headers=_HEADERS,
            name="/v2/models/pet_breed_trt/infer",
        )
