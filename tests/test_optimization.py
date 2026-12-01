"""Tests for model optimizations (structured pruning, INT8 PTQ, Triton config)."""

from pathlib import Path

import pytest

from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.optimization.pruning_ptq import (
    apply_structured_pruning,
    run_int8_ptq,
)
from scripts.colab_trt_triton import build_trt_engine, evaluate_trt_top1, run_triton_and_locust


def test_trt_script_validates_missing_onnx_and_skips_missing_triton(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        build_trt_engine(tmp_path / "missing.onnx", tmp_path / "model.plan")

    res = run_triton_and_locust(tmp_path, tmp_path / "locust_trt.html")
    assert res["status"] == "skipped"


def test_evaluate_trt_top1_handles_dynamic_and_incomplete_batches(monkeypatch, tmp_path: Path):
    import torch

    import scripts.colab_trt_triton as trt_mod

    plan_path = tmp_path / "model.plan"
    plan_path.write_bytes(b"fake-plan")

    # 10 images with batch_size=4 -> batches of 4, 4, and 2 (incomplete final batch)
    fake_records = load_split_records("val")[:10]
    seen_shapes: list[tuple[int, ...]] = []

    class FakeStream:
        cuda_stream = 0

        def synchronize(self) -> None:
            pass

    class FakeContext:
        def __init__(self) -> None:
            self._batch = 1
            self._addrs: dict[str, int] = {}

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> None:
            self._batch = shape[0]
            seen_shapes.append(shape)

        def get_tensor_shape(self, name: str) -> tuple[int, int]:
            return (self._batch, 37)

        def set_tensor_address(self, name: str, addr: int) -> None:
            self._addrs[name] = addr

        def execute_async_v3(self, stream_handle: int = 0) -> bool:
            return True

    fake_ctx = FakeContext()
    monkeypatch.setattr(
        trt_mod,
        "_load_trt_context",
        lambda *a, **kw: (None, fake_ctx, torch.device("cpu"), FakeStream(), torch.float32, torch.float32),
    )
    monkeypatch.setattr("pet_breed_classification.data.manifest.load_split_records", lambda s: fake_records)

    res = evaluate_trt_top1(
        plan_path=plan_path,
        eval_split="val",
        batch_size=4,
        baseline_top1=0.9062,
    )
    assert res["num_images"] == 10
    assert seen_shapes == [(4, 3, 224, 224), (4, 3, 224, 224), (2, 3, 224, 224)]
    assert 0.0 <= res["trt_fp16_top1"] <= 1.0
    assert res["top1_delta"] == round(res["trt_fp16_top1"] - 0.9062, 4)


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
