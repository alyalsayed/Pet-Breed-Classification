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
    passed, top1, msg = evaluate_quality_gate(calibration_path=tmp_path / "missing.json")
    assert passed is False
    assert top1 == 0.0
    assert "not found" in msg
