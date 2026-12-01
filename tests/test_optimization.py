"""Tests for model optimizations (structured pruning, INT8 PTQ, Triton config)."""

from pathlib import Path

import pytest

from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.models.architecture import build_model
from pet_breed_classification.optimization.pruning_ptq import (
    DEFAULT_EXCLUDED_ONNX_NODES,
    physically_prune_resnet50_bottlenecks,
    recalibrate_bn,
)
from scripts.colab_trt_triton import build_trt_engine, evaluate_trt_top1, run_triton_and_locust


def test_trt_script_validates_missing_onnx_and_skips_missing_triton(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        build_trt_engine(tmp_path / "missing.onnx", tmp_path / "model.plan")

    res = run_triton_and_locust(tmp_path, tmp_path / "locust_trt.html")
    assert res["status"] == "skipped"


def test_evaluate_trt_top1_handles_dynamic_and_incomplete_batches(monkeypatch, tmp_path: Path):
    import torch
    from PIL import Image

    import scripts.colab_trt_triton as trt_mod

    plan_path = tmp_path / "model.plan"
    plan_path.write_bytes(b"fake-plan")

    # Use synthetic image in tmp_path so CI never depends on data/raw/oxford-iiit-pet/
    fake_img = tmp_path / "synthetic.jpg"
    Image.new("RGB", (256, 256), color=(120, 90, 60)).save(fake_img)
    fake_records = [{"path": str(fake_img), "class_index": i % 37} for i in range(10)]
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


def test_physical_structured_pruning_reduces_params_and_preserves_residuals(tmp_path: Path):
    import torch

    model = build_model("resnet50", pretrained=False)
    base_params = sum(p.numel() for p in model.parameters())
    pruned_model, pruned_layers = physically_prune_resnet50_bottlenecks(model, sparsity_amount=0.25)
    pruned_params = sum(p.numel() for p in pruned_model.parameters())

    assert pruned_params < base_params
    assert len(pruned_layers) == 16

    pruned_model.eval()
    save_path = tmp_path / "pruned.pt"
    torch.save(pruned_model, save_path)
    reloaded = torch.load(save_path, map_location="cpu", weights_only=False)
    reloaded.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(pruned_model(x), reloaded(x), atol=1e-5)


def test_recalibrate_bn_updates_stats_without_changing_weights(monkeypatch):
    import torch

    model = build_model("resnet50", pretrained=False)
    conv_weight_before = model.conv1.weight.detach().clone()
    bn_mean_before = model.bn1.running_mean.detach().clone()

    # Use synthetic in-memory images via monkeypatched loader (no disk/dataset I/O)
    from PIL import Image

    fake_records = [{"path": f"fake_{i}.jpg", "class_index": i % 37} for i in range(4)]
    monkeypatch.setattr(
        "pet_breed_classification.optimization.pruning_ptq.load_split_records",
        lambda split: fake_records,
    )
    monkeypatch.setattr(
        "pet_breed_classification.data.transforms.load_image",
        lambda p: Image.new("RGB", (256, 256), color=(128, 128, 128)),
    )

    count = recalibrate_bn(model, num_images=4, device=torch.device("cpu"))
    assert count == 4
    assert torch.equal(model.conv1.weight, conv_weight_before)
    assert not torch.equal(model.bn1.running_mean, bn_mean_before)


def test_int8_ptq_config_supports_minmax_percentile_entropy():
    from onnxruntime.quantization import CalibrationMethod

    assert CalibrationMethod.MinMax is not None
    assert CalibrationMethod.Percentile is not None
    assert CalibrationMethod.Entropy is not None
    assert "/conv1/Conv" in DEFAULT_EXCLUDED_ONNX_NODES
    assert "/fc/Gemm" in DEFAULT_EXCLUDED_ONNX_NODES
