"""Day 12: Unified hardware-labeled benchmark aggregator across all optimization variants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from pet_breed_classification import config
from pet_breed_classification.optimization.pruning_ptq import _summarize_latencies


def benchmark_onnx_cpu(
    onnx_path: Path, num_runs: int = 60, warmup: int = 10
) -> dict[str, float]:
    """Measure single-image ORT CPUExecutionProvider latency on the current host."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    sample = np.random.default_rng(config.SPLIT_SEED).standard_normal(
        (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32
    )
    for _ in range(warmup):
        sess.run(None, {input_name: sample})
    latencies: list[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: sample})
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return _summarize_latencies(latencies)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def build_unified_benchmark(
    reports_dir: Path = Path("reports"),
    models_dir: Path = Path("models"),
    num_runs: int = 60,
    measure_local_onnx: bool = True,
    output_json: Path = Path("reports/day12_benchmark.json"),
) -> dict[str, Any]:
    """Build a unified, hardware-labeled benchmark table from historical and Day 12 reports."""
    host_label = f"{platform.processor() or platform.machine()} (local CPU)"
    rows: list[dict[str, Any]] = []
    baseline_top1 = 0.9062

    day10 = _load_json_if_exists(reports_dir / "cpu_benchmark_day10.json")
    if day10:
        backends = day10.get("backends", day10)
        for key, label in [
            ("pytorch_cpu", "PyTorch FP32 (Baseline)"),
            ("onnxruntime_cpu", "ONNX Runtime FP32"),
            ("openvino_cpu", "OpenVINO FP32"),
        ]:
            if key in backends:
                entry = backends[key]
                rows.append(
                    {
                        "variant": label,
                        "hardware": "Intel i5-4590 (4C CPU)",
                        "eval_split": "test",
                        "top1": baseline_top1,
                        "top1_delta": 0.0,
                        "size_mb": entry.get("size_mb"),
                        "p50_ms": entry.get("p50_ms"),
                        "p95_ms": entry.get("p95_ms"),
                        "throughput_rps": entry.get("throughput_rps"),
                    }
                )

    day11 = _load_json_if_exists(reports_dir / "cpu_optimization.json")
    if day11:
        pruning = day11.get("physical_structured_pruning", {})
        if pruning:
            rows.append(
                {
                    "variant": "Physical Pruning (25% bottleneck + FT)",
                    "hardware": "Colab x86_64 (2 vCPU)",
                    "eval_split": pruning.get("eval_split", "test"),
                    "top1": pruning.get("pruned_top1"),
                    "top1_delta": round(
                        (pruning.get("pruned_top1", 0.0)) - baseline_top1, 4
                    ),
                    "size_mb": pruning.get("size_mb"),
                    "p50_ms": pruning.get("cpu_latency", {}).get("p50_ms"),
                    "p95_ms": pruning.get("cpu_latency", {}).get("p95_ms"),
                    "throughput_rps": pruning.get("cpu_latency", {}).get(
                        "throughput_rps"
                    ),
                }
            )
        ptq = day11.get("int8_ptq_symmetric") or day11.get("int8_ptq", {})
        if ptq:
            rows.append(
                {
                    "variant": "INT8 PTQ (QInt8 + Percentile)",
                    "hardware": "Colab x86_64 (2 vCPU)",
                    "eval_split": ptq.get("eval_split", "test"),
                    "top1": ptq.get("int8_onnx_top1"),
                    "top1_delta": round(
                        (ptq.get("int8_onnx_top1", 0.0)) - baseline_top1, 4
                    ),
                    "size_mb": ptq.get("int8_size_mb"),
                    "p50_ms": ptq.get("cpu_latency", {}).get("p50_ms"),
                    "p95_ms": ptq.get("cpu_latency", {}).get("p95_ms"),
                    "throughput_rps": ptq.get("cpu_latency", {}).get("throughput_rps"),
                }
            )

    qat = _load_json_if_exists(reports_dir / "day12_qat.json")
    if qat:
        qat_onnx = models_dir / "resnet50_qat.onnx"
        lat = (
            benchmark_onnx_cpu(qat_onnx, num_runs=num_runs)
            if (measure_local_onnx and qat_onnx.exists())
            else qat.get("latency_cpu_ort", {})
        )
        hw = (
            host_label
            if (measure_local_onnx and qat_onnx.exists())
            else "Colab x86_64 (2 vCPU)"
        )
        rows.append(
            {
                "variant": "INT8 QAT (FX QDQ ONNX)",
                "hardware": hw,
                "eval_split": qat.get("eval_split", "test"),
                "top1": qat.get("qat_test_top1"),
                "top1_delta": round((qat.get("qat_test_top1", 0.0)) - baseline_top1, 4),
                "size_mb": qat.get("onnx_size_mb"),
                "p50_ms": lat.get("p50_ms"),
                "p95_ms": lat.get("p95_ms"),
                "throughput_rps": lat.get("throughput_rps"),
            }
        )

    kd = _load_json_if_exists(reports_dir / "day12_distillation.json")
    if kd:
        kd_onnx = models_dir / "mobilenet_v3_small_distilled.onnx"
        lat = (
            benchmark_onnx_cpu(kd_onnx, num_runs=num_runs)
            if (measure_local_onnx and kd_onnx.exists())
            else {}
        )
        rows.append(
            {
                "variant": "Distilled MobileNetV3-Small (KD)",
                "hardware": host_label
                if (measure_local_onnx and kd_onnx.exists())
                else "Colab T4 / CPU",
                "eval_split": kd.get("eval_split", "test"),
                "top1": kd.get("test_top1_onnx"),
                "top1_delta": round((kd.get("test_top1_onnx", 0.0)) - baseline_top1, 4),
                "size_mb": kd.get("onnx_size_mb"),
                "p50_ms": lat.get("p50_ms"),
                "p95_ms": lat.get("p95_ms"),
                "throughput_rps": lat.get("throughput_rps"),
            }
        )

    trt = _load_json_if_exists(reports_dir / "trt_benchmark.json")
    if trt:
        gpu_bench = trt.get("gpu_benchmark", trt)
        acc_eval = trt.get("accuracy_eval", trt)
        plan_size = trt.get("engine", trt).get("plan_size_mb")
        trt_top1 = acc_eval.get("trt_fp16_top1", 0.0)
        for bkey, blabel in [
            ("batch_1", "TensorRT 11.5 FP16 (batch=1)"),
            ("batch_8", "TensorRT 11.5 FP16 (batch=8)"),
        ]:
            bentry = gpu_bench.get(bkey)
            if bentry:
                rows.append(
                    {
                        "variant": blabel,
                        "hardware": "NVIDIA Tesla T4 (GPU)",
                        "eval_split": acc_eval.get("eval_split", "test"),
                        "top1": trt_top1,
                        "top1_delta": round(trt_top1 - baseline_top1, 4),
                        "size_mb": plan_size,
                        "p50_ms": bentry.get("p50_ms"),
                        "p95_ms": bentry.get("p95_ms"),
                        "throughput_rps": bentry.get("throughput_img_per_sec"),
                    }
                )

    summary = {"baseline_fp32_top1": baseline_top1, "variants": rows}
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 12: Unified hardware-labeled benchmark report"
    )
    parser.add_argument("--num-runs", type=int, default=60)
    parser.add_argument("--no-local-onnx", action="store_true")
    parser.add_argument(
        "--output-json", type=Path, default=Path("reports/day12_benchmark.json")
    )
    args = parser.parse_args()

    res = build_unified_benchmark(
        num_runs=args.num_runs,
        measure_local_onnx=not args.no_local_onnx,
        output_json=args.output_json,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
