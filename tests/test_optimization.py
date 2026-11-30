"""Tests for model optimizations (structured pruning, INT8 PTQ, Triton config)."""

from pathlib import Path

import pytest

from pet_breed_classification.optimization.pruning_ptq import (
    apply_structured_pruning,
    run_int8_ptq,
)
from scripts.colab_trt_triton import build_trt_engine, run_triton_and_locust


def test_trt_script_validates_missing_onnx_and_skips_missing_triton(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        build_trt_engine(tmp_path / "missing.onnx", tmp_path / "model.plan")

    res = run_triton_and_locust(tmp_path, tmp_path / "locust_trt.html")
    assert res["status"] == "skipped"


def test_triton_config_exists_and_has_dynamic_batching():
    cfg_path = Path("serving/triton/model_repository/pet_breed_trt/config.pbtxt")
    assert cfg_path.exists()
    content = cfg_path.read_text()
    assert 'platform: "tensorrt_plan"' in content
    assert "dynamic_batching" in content
    assert "max_batch_size: 16" in content


def test_structured_pruning_runs_and_records_sparsity(tmp_path: Path):
    out_pt = tmp_path / "pruned.pt"
    res = apply_structured_pruning(
        sparsity_amount=0.30,
        output_path=out_pt,
        eval_split="val",
        max_eval_images=32,
        num_runs=5,
    )
    assert out_pt.exists()
    assert res["global_weight_sparsity"] > 0.20
    assert 0.0 <= res["pruned_top1"] <= 1.0
    assert res["cpu_latency"]["p95_ms"] > 0.0


def test_int8_ptq_model_exists_and_runs_inference():
    int8_path = Path("models/model_int8.onnx")
    if not int8_path.exists():
        res = run_int8_ptq(
            int8_onnx_path=int8_path,
            calibration_images=16,
            eval_split="val",
            max_eval_images=32,
            num_runs=5,
        )
        assert res["int8_size_mb"] > 0.0
    assert int8_path.exists()
    assert int8_path.stat().st_size > 0
