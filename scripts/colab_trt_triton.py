"""Colab T4 GPU script: build TensorRT FP16 engine via TensorRT Python API, optionally serve via Triton + Locust."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

import httpx


def verify_gpu_available() -> str:
    """Verify an NVIDIA GPU is available via nvidia-smi and return its name/memory string."""
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(
            "nvidia-smi not found. This script requires an NVIDIA GPU runtime (e.g., Google Colab T4)."
        )
    try:
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Failed to query NVIDIA GPU via nvidia-smi: {exc.output}") from exc

    if not gpu_info:
        raise RuntimeError("nvidia-smi returned no active NVIDIA GPU.")
    print(f"Detected GPU: {gpu_info}")
    return gpu_info


def build_trt_engine(
    onnx_path: Path,
    plan_path: Path,
    input_name: str = "input",
    min_batch: int = 1,
    opt_batch: int = 8,
    max_batch: int = 16,
    workspace_bytes: int = 1 << 30,
) -> dict[str, Any]:
    """Parse ONNX and build a TensorRT engine with dynamic batching using the TensorRT Python API."""
    if not onnx_path.exists() or onnx_path.stat().st_size == 0:
        raise FileNotFoundError(f"ONNX model not found or empty: {onnx_path}")

    try:
        import tensorrt as trt
    except ImportError as exc:
        raise RuntimeError(
            "The 'tensorrt' Python package is not installed. Install it in Colab with: pip install tensorrt"
        ) from exc

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)

    print(f"Parsing ONNX model ({onnx_path}) with TensorRT {trt.__version__}...")
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parsing failed:\n" + "\n".join(errors))

    network_inputs = [network.get_input(i).name for i in range(network.num_inputs)]
    if input_name not in network_inputs:
        raise ValueError(
            f"Expected input tensor '{input_name}' in ONNX network, found: {network_inputs}"
        )

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)

    has_fp16_flag = hasattr(trt.BuilderFlag, "FP16")
    fp16_enabled = False
    if has_fp16_flag:
        fp16_supported = bool(getattr(builder, "platform_has_fast_fp16", False))
        if not fp16_supported:
            try:
                import torch

                if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 7:
                    fp16_supported = True
            except Exception:
                pass
        if fp16_supported:
            config.set_flag(trt.BuilderFlag.FP16)
            fp16_enabled = True
            print("FP16 precision enabled via BuilderFlag.FP16.")
        else:
            print("Warning: FP16 fast math not supported on this device; building FP32 engine.")
    else:
        # TensorRT 11+ removed BuilderFlag.FP16 in favor of strongly typed ONNX graphs
        try:
            import onnx
            from onnxconverter_common import float16

            fp16_onnx_path = onnx_path.with_name(f"{onnx_path.stem}_fp16.onnx")
            fp16_model = float16.convert_float_to_float16(
                onnx.load(str(onnx_path)), keep_io_types=True
            )
            onnx.save(fp16_model, str(fp16_onnx_path))

            network = builder.create_network()
            parser = trt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(fp16_onnx_path)):
                errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise RuntimeError("FP16 ONNX parsing failed:\n" + "\n".join(errors))
            fp16_enabled = True
            print(f"FP16 precision enabled via strongly typed ONNX ({fp16_onnx_path.name}).")
        except ImportError:
            print(
                "Note: TensorRT 11+ uses strongly typed networks (BuilderFlag.FP16 removed). "
                "Install 'onnxconverter-common' for FP16 ONNX conversion; building FP32 engine."
            )

    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_name,
        min=(min_batch, 3, 224, 224),
        opt=(opt_batch, 3, 224, 224),
        max=(max_batch, 3, 224, 224),
    )
    config.add_optimization_profile(profile)

    print(
        f"Building serialized TensorRT engine (batch min={min_batch}, opt={opt_batch}, max={max_batch})..."
    )
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT builder.build_serialized_network() returned None.")

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with plan_path.open("wb") as f:
        f.write(serialized_engine)

    if not plan_path.exists() or plan_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write TensorRT engine file to {plan_path}")

    plan_size_mb = round(plan_path.stat().st_size / (1024 * 1024), 2)
    print(f"Saved TensorRT engine to {plan_path} ({plan_size_mb} MB)")

    return {
        "tensorrt_version": str(trt.__version__),
        "fp16_enabled": fp16_enabled,
        "plan_path": str(plan_path),
        "plan_size_mb": plan_size_mb,
        "dynamic_batch": {"min": min_batch, "opt": opt_batch, "max": max_batch},
    }


def _load_trt_context(
    plan_path: Path,
    input_name: str = "input",
    output_name: str = "logits",
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Deserialize a TensorRT plan and create an execution context + CUDA stream."""
    import tensorrt as trt
    import torch

    if not plan_path.exists() or plan_path.stat().st_size == 0:
        raise FileNotFoundError(f"TensorRT engine not found or empty: {plan_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False; CUDA GPU required.")

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize TensorRT engine from {plan_path}")

    context = engine.create_execution_context()
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)

    dtype_map = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
    }
    in_dtype = dtype_map.get(engine.get_tensor_dtype(input_name), torch.float32)
    out_dtype = dtype_map.get(engine.get_tensor_dtype(output_name), torch.float32)
    return engine, context, device, stream, in_dtype, out_dtype


def benchmark_trt_engine(
    plan_path: Path,
    input_name: str = "input",
    output_name: str = "logits",
    batch_sizes: tuple[int, ...] = (1, 8),
    num_warmup: int = 20,
    num_runs: int = 100,
) -> dict[str, Any]:
    """Benchmark the serialized TensorRT engine directly on CUDA using execute_async_v3."""
    import numpy as np
    import torch

    _, context, device, stream, in_dtype, out_dtype = _load_trt_context(
        plan_path, input_name=input_name, output_name=output_name
    )

    results: dict[str, Any] = {}
    for bs in batch_sizes:
        input_shape = (bs, 3, 224, 224)
        context.set_input_shape(input_name, input_shape)
        output_shape = tuple(context.get_tensor_shape(output_name))

        in_tensor = torch.randn(input_shape, dtype=in_dtype, device=device)
        out_tensor = torch.empty(output_shape, dtype=out_dtype, device=device)
        context.set_tensor_address(input_name, in_tensor.data_ptr())
        context.set_tensor_address(output_name, out_tensor.data_ptr())

        for _ in range(num_warmup):
            context.execute_async_v3(stream_handle=stream.cuda_stream)
        stream.synchronize()

        latencies_ms: list[float] = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            if not context.execute_async_v3(stream_handle=stream.cuda_stream):
                raise RuntimeError("TensorRT execute_async_v3 returned False.")
            stream.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        results[f"batch_{bs}"] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "mean_ms": round(mean_ms, 3),
            "throughput_img_per_sec": round((bs * 1000.0) / mean_ms, 2) if mean_ms > 0 else 0.0,
        }
    return results


def evaluate_trt_top1(
    plan_path: Path,
    eval_split: str = "test",
    batch_size: int = 8,
    baseline_top1: float = 0.9062,
    input_name: str = "input",
    output_name: str = "logits",
    max_eval_images: int | None = None,
) -> dict[str, Any]:
    """Evaluate TensorRT engine Top-1 accuracy on ``eval_split`` using execute_async_v3."""
    import torch

    from pet_breed_classification.data import transforms as features
    from pet_breed_classification.data.manifest import load_split_records

    records = load_split_records(eval_split)
    if max_eval_images is not None:
        records = records[:max_eval_images]
    if not records:
        raise ValueError(f"No records found for split '{eval_split}'.")

    first_img = Path(records[0]["path"])
    if not first_img.exists():
        raise FileNotFoundError(
            f"Dataset image not found at '{first_img}'. "
            "Ensure Oxford-IIIT Pet is present under data/raw/oxford-iiit-pet/."
        )

    _, context, device, stream, in_dtype, out_dtype = _load_trt_context(
        plan_path, input_name=input_name, output_name=output_name
    )
    eval_tf = features.get_eval_transform()

    correct = 0
    total = 0
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        in_tensor = (
            torch.stack([eval_tf(features.load_image(Path(r["path"]))) for r in chunk])
            .to(device=device, dtype=in_dtype)
            .contiguous()
        )
        context.set_input_shape(input_name, tuple(in_tensor.shape))
        output_shape = tuple(context.get_tensor_shape(output_name))
        out_tensor = torch.empty(output_shape, dtype=out_dtype, device=device)

        context.set_tensor_address(input_name, in_tensor.data_ptr())
        context.set_tensor_address(output_name, out_tensor.data_ptr())

        if not context.execute_async_v3(stream_handle=stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 returned False during evaluation.")
        stream.synchronize()

        preds = out_tensor.argmax(dim=1).cpu()
        targets = torch.tensor([int(r["class_index"]) for r in chunk], dtype=torch.long)
        correct += int((preds == targets).sum().item())
        total += len(chunk)

    trt_top1 = correct / max(total, 1)
    top1_delta = trt_top1 - baseline_top1
    print(
        f"TensorRT {eval_split} Top-1: {trt_top1:.4f} ({correct}/{total}) | "
        f"Delta vs FP32 ({baseline_top1:.4f}): {top1_delta:+.4f}"
    )
    return {
        "eval_split": eval_split,
        "num_images": total,
        "correct": correct,
        "batch_size": batch_size,
        "baseline_fp32_top1": round(baseline_top1, 4),
        "trt_fp16_top1": round(trt_top1, 4),
        "top1_delta": round(top1_delta, 4),
    }


def run_triton_and_locust(
    model_repo: Path,
    locust_html: Path,
    users: int = 8,
    spawn_rate: int = 4,
    duration: str = "30s",
) -> dict[str, Any]:
    """Launch tritonserver if available, run Locust load test, and return benchmark status."""
    if shutil.which("tritonserver") is None:
        msg = "tritonserver executable not found in PATH; skipping Triton + Locust benchmark."
        print(msg)
        return {"status": "skipped", "reason": msg}

    if shutil.which("locust") is None:
        msg = "locust executable not found in PATH; skipping Triton + Locust benchmark."
        print(msg)
        return {"status": "skipped", "reason": msg}

    proc = subprocess.Popen(
        [
            "tritonserver",
            f"--model-repository={model_repo}",
            "--http-port=8000",
            "--grpc-port=8001",
            "--metrics-port=8002",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError(f"tritonserver exited early:\n{proc.stdout.read()}")
            try:
                r = httpx.get("http://127.0.0.1:8000/v2/health/ready", timeout=2.0)
                if r.status_code == 200:
                    print("Triton ready on :8000")
                    break
            except Exception:
                pass
            time.sleep(1.0)
        else:
            raise TimeoutError("Triton failed to become ready within 60s")

        locust_html.parent.mkdir(parents=True, exist_ok=True)
        csv_prefix = locust_html.with_suffix("")
        subprocess.run(
            [
                "locust",
                "-f",
                "tests/locustfile_triton.py",
                "--headless",
                "--host",
                "http://127.0.0.1:8000",
                "-u",
                str(users),
                "-r",
                str(spawn_rate),
                "-t",
                duration,
                "--html",
                str(locust_html),
                "--csv",
                str(csv_prefix),
                "--only-summary",
            ],
            check=True,
        )
        return {
            "status": "completed",
            "locust_report": str(locust_html),
            "locust_csv": f"{csv_prefix}_stats.csv",
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-path", type=Path, default=Path("models/resnet50_best.onnx"))
    parser.add_argument(
        "--model-repo",
        type=Path,
        default=Path("serving/triton/model_repository"),
    )
    parser.add_argument("--locust-html", type=Path, default=Path("reports/locust_trt.html"))
    parser.add_argument("--bench-json", type=Path, default=Path("reports/trt_benchmark.json"))
    parser.add_argument("--eval-split", default="test", choices=("val", "test"))
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--baseline-top1", type=float, default=0.9062)
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing model.plan")
    parser.add_argument("--skip-eval", action="store_true", help="Skip Top-1 accuracy evaluation")
    parser.add_argument("--skip-triton", action="store_true", help="Skip Triton + Locust benchmark")
    args = parser.parse_args()

    gpu_info = verify_gpu_available()
    plan_path = args.model_repo / "pet_breed_trt" / "1" / "model.plan"

    existing: dict[str, Any] = {}
    if args.bench_json.exists():
        try:
            existing = json.loads(args.bench_json.read_text())
        except Exception:
            existing = {}

    if args.skip_build and plan_path.exists():
        engine_meta = existing.get("engine") or {
            "plan_path": str(plan_path),
            "plan_size_mb": round(plan_path.stat().st_size / (1024 * 1024), 2),
        }
        gpu_bench = existing.get("gpu_benchmark") or benchmark_trt_engine(plan_path)
    else:
        engine_meta = build_trt_engine(args.onnx_path, plan_path)
        gpu_bench = benchmark_trt_engine(plan_path)

    if args.skip_eval:
        accuracy_eval = existing.get("accuracy_eval", {"status": "skipped"})
    else:
        accuracy_eval = evaluate_trt_top1(
            plan_path,
            eval_split=args.eval_split,
            batch_size=args.eval_batch_size,
            baseline_top1=args.baseline_top1,
        )

    if args.skip_triton:
        triton_meta = {"status": "skipped", "reason": "--skip-triton flag provided"}
    else:
        triton_meta = run_triton_and_locust(args.model_repo, args.locust_html)

    trt_ver = engine_meta.get("tensorrt_version") or existing.get("software", {}).get("tensorrt")
    report = {
        "hardware": {"gpu": gpu_info, "platform": platform.platform()},
        "software": {"python": platform.python_version(), "tensorrt": trt_ver},
        "engine": engine_meta,
        "gpu_benchmark": gpu_bench,
        "accuracy_eval": accuracy_eval,
        "triton_benchmark": triton_meta,
    }
    args.bench_json.parent.mkdir(parents=True, exist_ok=True)
    args.bench_json.write_text(json.dumps(report, indent=2))
    print("Saved metadata to:", args.bench_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
