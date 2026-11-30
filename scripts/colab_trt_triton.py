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

    fp16_supported = bool(getattr(builder, "platform_has_fast_fp16", False))
    if fp16_supported:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 precision enabled (platform_has_fast_fp16=True).")
    else:
        print("Warning: FP16 fast math not reported by platform; building FP32 engine.")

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
        "fp16_enabled": fp16_supported,
        "plan_path": str(plan_path),
        "plan_size_mb": plan_size_mb,
        "dynamic_batch": {"min": min_batch, "opt": opt_batch, "max": max_batch},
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
    parser.add_argument("--skip-triton", action="store_true", help="Build TensorRT engine only")
    args = parser.parse_args()

    gpu_info = verify_gpu_available()
    plan_path = args.model_repo / "pet_breed_trt" / "1" / "model.plan"
    engine_meta = build_trt_engine(args.onnx_path, plan_path)

    if args.skip_triton:
        triton_meta = {"status": "skipped", "reason": "--skip-triton flag provided"}
    else:
        triton_meta = run_triton_and_locust(args.model_repo, args.locust_html)

    report = {
        "hardware": {"gpu": gpu_info, "platform": platform.platform()},
        "software": {"python": platform.python_version(), "tensorrt": engine_meta["tensorrt_version"]},
        "engine": engine_meta,
        "triton_benchmark": triton_meta,
    }
    args.bench_json.parent.mkdir(parents=True, exist_ok=True)
    args.bench_json.write_text(json.dumps(report, indent=2))
    print("Saved metadata to:", args.bench_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
