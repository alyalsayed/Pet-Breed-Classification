"""CPU-compatible model optimizations: structured pruning and static INT8 PTQ."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.models.architecture import build_model
from pet_breed_classification.registry.resolver import resolve_model_artifacts


class PetCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader yielding preprocessed validation images for INT8 PTQ."""

    def __init__(self, input_name: str, split: str = "val", max_images: int = 128) -> None:
        self.input_name = input_name
        self.records = load_split_records(split)[:max_images]
        self.eval_tf = features.get_eval_transform()
        self._iter = iter(self.records)

    def get_next(self) -> dict[str, np.ndarray] | None:
        rec = next(self._iter, None)
        if rec is None:
            return None
        img = features.load_image(Path(rec["path"]))
        tensor = self.eval_tf(img).unsqueeze(0).numpy().astype(np.float32)
        return {self.input_name: tensor}

    def rewind(self) -> None:
        self._iter = iter(self.records)


def _summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(mean_ms, 2),
        "throughput_rps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _evaluate_pytorch_top1(model: nn.Module, split: str, max_images: int | None = None) -> float:
    records = load_split_records(split)
    if max_images is not None:
        records = records[:max_images]
    eval_tf = features.get_eval_transform()
    correct = 0
    total = 0
    batch_size = 32
    model.eval()
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            chunk = records[i : i + batch_size]
            tensors = torch.stack([eval_tf(features.load_image(Path(r["path"]))) for r in chunk])
            targets = torch.tensor([int(r["class_index"]) for r in chunk], dtype=torch.long)
            preds = model(tensors).argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += len(chunk)
    return correct / max(total, 1)


def _evaluate_ort_top1(onnx_path: Path, split: str, max_images: int | None = None) -> float:
    records = load_split_records(split)
    if max_images is not None:
        records = records[:max_images]
    eval_tf = features.get_eval_transform()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    correct = 0
    total = 0
    batch_size = 32
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        tensors = torch.stack([eval_tf(features.load_image(Path(r["path"]))) for r in chunk]).numpy()
        targets = np.array([int(r["class_index"]) for r in chunk], dtype=np.int64)
        logits = session.run(None, {input_name: tensors})[0]
        preds = np.argmax(logits, axis=1)
        correct += int((preds == targets).sum())
        total += len(chunk)
    return correct / max(total, 1)


def apply_structured_pruning(
    backbone_name: str = "resnet50",
    sparsity_amount: float = 0.30,
    output_path: Path = Path("models/resnet50_pruned.pt"),
    eval_split: str = "test",
    max_eval_images: int | None = None,
    num_runs: int = 60,
) -> dict[str, Any]:
    """Apply L2 structured channel pruning to Conv2d layers and measure sparsity, accuracy, and latency."""
    artifacts = resolve_model_artifacts(backbone_name=backbone_name)
    base_model = build_model(backbone_name, pretrained=False)
    base_model.load_state_dict(torch.load(artifacts.weights_path, map_location="cpu", weights_only=True))
    base_model.eval()
    baseline_top1 = _evaluate_pytorch_top1(base_model, eval_split, max_images=max_eval_images)

    pruned_model = build_model(backbone_name, pretrained=False)
    pruned_model.load_state_dict(torch.load(artifacts.weights_path, map_location="cpu", weights_only=True))
    for module in pruned_model.modules():
        if isinstance(module, nn.Conv2d):
            prune.ln_structured(module, name="weight", amount=sparsity_amount, n=2, dim=0)
            prune.remove(module, "weight")
    pruned_model.eval()

    total_params = 0
    zero_params = 0
    for p in pruned_model.parameters():
        total_params += p.numel()
        zero_params += int((p == 0).sum().item())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pruned_model.state_dict(), output_path)

    pruned_top1 = _evaluate_pytorch_top1(pruned_model, eval_split, max_images=max_eval_images)

    sample = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    with torch.no_grad():
        for _ in range(10):
            _ = pruned_model(sample)
        latencies = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = pruned_model(sample)
            latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "technique": "structured_pruning_l2_conv2d",
        "target_channel_sparsity": sparsity_amount,
        "global_weight_sparsity": round(zero_params / max(total_params, 1), 4),
        "total_params": total_params,
        "zero_params": zero_params,
        "eval_split": eval_split,
        "baseline_top1": round(baseline_top1, 4),
        "pruned_top1": round(pruned_top1, 4),
        "top1_delta": round(pruned_top1 - baseline_top1, 4),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
        "weights_path": str(output_path),
        "cpu_latency": _summarize_latencies(latencies),
    }


def run_int8_ptq(
    fp32_onnx_path: Path = Path("models/resnet50_best.onnx"),
    int8_onnx_path: Path = Path("models/model_int8.onnx"),
    calibration_split: str = "val",
    calibration_images: int = 128,
    eval_split: str = "test",
    max_eval_images: int | None = None,
    num_runs: int = 60,
) -> dict[str, Any]:
    """Run static INT8 PTQ with a calibration set and benchmark ORT CPU latency and top-1."""
    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    preproc_path = int8_onnx_path.with_name(f"{fp32_onnx_path.stem}_preproc.onnx")

    quant_pre_process(str(fp32_onnx_path), str(preproc_path))
    sess = ort.InferenceSession(str(preproc_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    reader = PetCalibrationDataReader(
        input_name=input_name,
        split=calibration_split,
        max_images=calibration_images,
    )
    quantize_static(
        model_input=str(preproc_path),
        model_output=str(int8_onnx_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    preproc_path.unlink(missing_ok=True)

    fp32_top1 = _evaluate_ort_top1(fp32_onnx_path, eval_split, max_images=max_eval_images)
    int8_top1 = _evaluate_ort_top1(int8_onnx_path, eval_split, max_images=max_eval_images)

    sample_np = np.random.default_rng(42).standard_normal(
        (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32
    )
    int8_sess = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
    int8_input = int8_sess.get_inputs()[0].name
    for _ in range(10):
        _ = int8_sess.run(None, {int8_input: sample_np})
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = int8_sess.run(None, {int8_input: sample_np})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "technique": "int8_ptq_static_qdq",
        "calibration_split": calibration_split,
        "calibration_images": calibration_images,
        "eval_split": eval_split,
        "fp32_onnx_top1": round(fp32_top1, 4),
        "int8_onnx_top1": round(int8_top1, 4),
        "top1_delta": round(int8_top1 - fp32_top1, 4),
        "fp32_size_mb": round(fp32_onnx_path.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": round(int8_onnx_path.stat().st_size / (1024 * 1024), 2),
        "onnx_path": str(int8_onnx_path),
        "cpu_latency": _summarize_latencies(latencies),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparsity", type=float, default=0.30)
    parser.add_argument("--calib-images", type=int, default=128)
    parser.add_argument("--eval-split", default="test", choices=("val", "test"))
    parser.add_argument("--max-eval-images", type=int, default=None)
    parser.add_argument("--num-runs", type=int, default=60)
    parser.add_argument("--output-json", type=Path, default=Path("reports/cpu_optimization.json"))
    args = parser.parse_args()

    pruning_res = apply_structured_pruning(
        sparsity_amount=args.sparsity,
        eval_split=args.eval_split,
        max_eval_images=args.max_eval_images,
        num_runs=args.num_runs,
    )
    ptq_res = run_int8_ptq(
        calibration_images=args.calib_images,
        eval_split=args.eval_split,
        max_eval_images=args.max_eval_images,
        num_runs=args.num_runs,
    )

    report = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
        },
        "structured_pruning": pruning_res,
        "int8_ptq": ptq_res,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
