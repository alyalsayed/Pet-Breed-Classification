"""Tests for the CI top-1 accuracy quality gate."""

import json
from pathlib import Path

from pet_breed_classification.evaluation.quality_gate import evaluate_quality_gate


def test_quality_gate_passes_for_production_calibration():
    passed, top1, msg = evaluate_quality_gate()
    assert passed is True
    assert top1 >= 0.90
    assert "PASSED" in msg


def test_quality_gate_fails_below_threshold(tmp_path: Path):
    cal_file = tmp_path / "cal.json"
    cal_file.write_text(json.dumps({"overall_accuracy": 0.72}))

    passed, top1, msg = evaluate_quality_gate(calibration_path=cal_file, min_top1=0.90)
    assert passed is False
    assert top1 == 0.72
    assert "FAILED" in msg


def test_quality_gate_fails_when_file_missing(tmp_path: Path):
    passed, top1, msg = evaluate_quality_gate(
        calibration_path=tmp_path / "missing.json"
    )
    assert passed is False
    assert top1 == 0.0
    assert "not found" in msg


def test_quality_gate_validates_onnx_model(tmp_path: Path):
    passed, top1, msg = evaluate_quality_gate(onnx_path=tmp_path / "missing.onnx")
    assert passed is False
    assert "not found" in msg

    bad_onnx = tmp_path / "bad.onnx"
    bad_onnx.write_bytes(b"not-an-onnx-model")
    passed_bad, _, msg_bad = evaluate_quality_gate(onnx_path=bad_onnx)
    assert passed_bad is False
    assert "ONNX validation error" in msg_bad

    real_onnx = Path("models/resnet50_best.onnx")
    if real_onnx.exists():
        passed_ok, top1_ok, msg_ok = evaluate_quality_gate(onnx_path=real_onnx)
        assert passed_ok is True
        assert top1_ok >= 0.90
        assert "ONNX verified" in msg_ok
