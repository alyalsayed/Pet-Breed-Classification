"""ONNX export, PyTorch-vs-ONNX parity verification, and ONNX Runtime / OpenVINO CPU benchmarking."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import openvino as ov
import torch

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.models.architecture import build_model
from pet_breed_classification.registry.resolver import resolve_model_artifacts


def export_to_onnx(
    backbone_name: str = "resnet50",
    output_path: Path = Path("models/resnet50_best.onnx"),
    checkpoint_dir: Path | None = None,
    opset_version: int = 17,
) -> Path:
    """Export the resolved PyTorch model to a verified ONNX file with dynamic batch axis."""
    artifacts = resolve_model_artifacts(
        checkpoint_dir=checkpoint_dir,
        backbone_name=backbone_name,
    )
    model = build_model(backbone_name, pretrained=False)
    state_dict = torch.load(artifacts.weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    return output_path


def verify_onnx_parity(
    onnx_path: Path = Path("models/resnet50_best.onnx"),
    backbone_name: str = "resnet50",
    checkpoint_dir: Path | None = None,
    num_images: int = 200,
    atol: float = 1e-4,
    split: str = "val",
) -> dict[str, Any]:
    """Verify PyTorch vs ONNX Runtime logit agreement within ``atol`` across ``num_images``."""
    artifacts = resolve_model_artifacts(
        checkpoint_dir=checkpoint_dir,
        backbone_name=backbone_name,
    )
    model = build_model(backbone_name, pretrained=False)
    state_dict = torch.load(artifacts.weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = ort_session.get_inputs()[0].name

    records = load_split_records(split)[:num_images]
    if len(records) < num_images:
        raise ValueError(f"Expected at least {num_images} images in split '{split}', found {len(records)}")

    eval_tf = features.get_eval_transform()
    max_abs_diff = 0.0
    total_abs_diff = 0.0
    total_elements = 0

    batch_size = 32
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        tensors = torch.stack([eval_tf(features.load_image(Path(rec["path"]))) for rec in chunk])

        with torch.no_grad():
            pt_logits = model(tensors).numpy()

        ort_logits = ort_session.run(None, {input_name: tensors.numpy()})[0]
        diff = np.abs(pt_logits - ort_logits)
        max_abs_diff = max(max_abs_diff, float(diff.max()))
        total_abs_diff += float(diff.sum())
        total_elements += int(diff.size)

    mean_abs_diff = total_abs_diff / max(total_elements, 1)
    passed = max_abs_diff <= atol
    if not passed:
        raise AssertionError(
            f"ONNX parity failed: max_abs_diff={max_abs_diff:.6e} > atol={atol:.6e} across {len(records)} images"
        )

    return {
        "num_images": len(records),
        "split": split,
        "atol": atol,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "passed": passed,
    }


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


def benchmark_cpu_backends(
    onnx_path: Path = Path("models/resnet50_best.onnx"),
    backbone_name: str = "resnet50",
    checkpoint_dir: Path | None = None,
    num_warmup: int = 10,
    num_runs: int = 60,
    output_json: Path = Path("reports/cpu_benchmark_day10.json"),
) -> dict[str, Any]:
    """Benchmark PyTorch CPU, ONNX Runtime CPU, and OpenVINO CPU inference latencies."""
    artifacts = resolve_model_artifacts(
        checkpoint_dir=checkpoint_dir,
        backbone_name=backbone_name,
    )
    pt_model = build_model(backbone_name, pretrained=False)
    state_dict = torch.load(artifacts.weights_path, map_location="cpu", weights_only=True)
    pt_model.load_state_dict(state_dict)
    pt_model.eval()

    sample_np = np.random.default_rng(42).standard_normal(
        (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32
    )
    sample_pt = torch.from_numpy(sample_np)

    # 1. PyTorch CPU
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = pt_model(sample_pt)
        pt_latencies = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = pt_model(sample_pt)
            pt_latencies.append((time.perf_counter() - t0) * 1000.0)

    # 2. ONNX Runtime CPU
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort_session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    ort_input = ort_session.get_inputs()[0].name
    for _ in range(num_warmup):
        _ = ort_session.run(None, {ort_input: sample_np})
    ort_latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = ort_session.run(None, {ort_input: sample_np})
        ort_latencies.append((time.perf_counter() - t0) * 1000.0)

    # 3. OpenVINO CPU
    core = ov.Core()
    ov_model = core.read_model(model=str(onnx_path))
    compiled_model = core.compile_model(ov_model, device_name="CPU")
    infer_request = compiled_model.create_infer_request()
    ov_input = compiled_model.input(0)
    for _ in range(num_warmup):
        _ = infer_request.infer({ov_input: sample_np})
    ov_latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = infer_request.infer({ov_input: sample_np})
        ov_latencies.append((time.perf_counter() - t0) * 1000.0)

    pt_size_mb = round(Path(artifacts.weights_path).stat().st_size / (1024 * 1024), 2)
    onnx_size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)

    results = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "openvino": ov.__version__,
        },
        "config": {"batch_size": 1, "num_warmup": num_warmup, "num_runs": num_runs},
        "backends": {
            "pytorch_cpu": {**_summarize_latencies(pt_latencies), "size_mb": pt_size_mb},
            "onnxruntime_cpu": {**_summarize_latencies(ort_latencies), "size_mb": onnx_size_mb},
            "openvino_cpu": {**_summarize_latencies(ov_latencies), "size_mb": onnx_size_mb},
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="resnet50", choices=config.SUPPORTED_BACKBONES)
    parser.add_argument("--onnx-path", type=Path, default=Path("models/resnet50_best.onnx"))
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--num-runs", type=int, default=60)
    args = parser.parse_args()

    export_to_onnx(backbone_name=args.backbone, output_path=args.onnx_path)
    parity = verify_onnx_parity(
        onnx_path=args.onnx_path,
        backbone_name=args.backbone,
        num_images=args.num_images,
        atol=args.atol,
    )
    print("ONNX Parity:", json.dumps(parity))
    bench = benchmark_cpu_backends(
        onnx_path=args.onnx_path,
        backbone_name=args.backbone,
        num_runs=args.num_runs,
    )
    print("CPU Benchmark:", json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
