"""Tests for ONNX export, 200-image PyTorch-vs-ONNX parity, and CPU inference backends."""

from pathlib import Path

import pytest

from pet_breed_classification.inference.cpu_backends import (
    export_to_onnx,
    verify_onnx_parity,
)

pytestmark = pytest.mark.integration


def test_onnx_export_and_200_image_parity():
    onnx_path = Path("models/resnet50_best.onnx")
    if not onnx_path.exists():
        export_to_onnx(output_path=onnx_path)

    result = verify_onnx_parity(onnx_path=onnx_path, num_images=200, atol=1e-4)
    assert result["passed"] is True
    assert result["num_images"] == 200
    assert result["max_abs_diff"] <= 1e-4
