"""Colab T4 GPU script: build TensorRT FP16 engine, serve via Triton, and run Locust benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import httpx


def build_trt_engine(onnx_path: Path, plan_path: Path) -> None:
    """Convert ONNX model to TensorRT FP16 plan with dynamic batching shapes."""
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={plan_path}",
        "--fp16",
        "--minShapes=input:1x3x224x224",
        "--optShapes=input:8x3x224x224",
        "--maxShapes=input:16x3x224x224",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_triton_and_locust(
    model_repo: Path,
    locust_html: Path,
    bench_json: Path,
    users: int = 8,
    spawn_rate: int = 4,
    duration: str = "30s",
) -> None:
    """Launch tritonserver, wait for readiness, run Locust, and save hardware/latency metadata."""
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

        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        plan_path = model_repo / "pet_breed_trt" / "1" / "model.plan"
        meta = {
            "hardware": {"gpu": gpu_name, "platform": platform.platform()},
            "plan_size_mb": round(plan_path.stat().st_size / (1024 * 1024), 2),
            "locust_report": str(locust_html),
            "locust_csv": f"{csv_prefix}_stats.csv",
        }
        bench_json.write_text(json.dumps(meta, indent=2))
        print("Saved:", bench_json)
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
    args = parser.parse_args()

    plan_path = args.model_repo / "pet_breed_trt" / "1" / "model.plan"
    build_trt_engine(args.onnx_path, plan_path)
    run_triton_and_locust(args.model_repo, args.locust_html, args.bench_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
