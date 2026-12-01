# Pet Breed Classification

An end-to-end MLOps pet breed classification service built on the **Oxford-IIIT Pet** dataset (37 breeds). Designed for a pet-care marketplace, the service returns breed predictions with **temperature-scaled calibrated confidence** and an explicit `"uncertain"` abstention decision when confidence falls below the calibrated threshold.

---

## Quickstart (3 Commands)

```bash
# 1. Install dependencies and project in editable mode
uv sync

# 2. Reproduce data splits, manifest, label map, and corruption suite
uv run dvc repro

# 3. Start the MLflow Model Registry and FastAPI serving stack on port 8000
docker compose up --build
```

---

## Calibration & Abstention

Temperature scaling is fitted on the held-out validation fold for the production `resnet50` model (`models/resnet50_best_calibration.json`):

| Metric | Value |
|---|---|
| **Backbone** | `resnet50` (`PetBreedClassifier@production`, v1) |
| **Temperature (`T`)** | `0.7726` |
| **ECE (Before → After)** | `0.0547` → `0.0369` |
| **Abstention Threshold** | `0.3481` |
| **Coverage** | `99.27%` (`0.9927`) |
| **Selective Accuracy** | `95.06%` (`0.9506`) |
| **Overall Val Accuracy** | `94.74%` (`0.9474`) |

Reliability diagrams and confusion matrix analysis are saved in `reports/calibration.png`, `reports/confusion_matrix.png`, and `reports/mlflow_comparison.png`.

---

## Serving Endpoints

### FastAPI (`http://localhost:8000`)
- `GET /health` — Returns `{status, model_version, num_classes}` (wired to Docker `HEALTHCHECK`).
- `POST /predict` — Accepts multipart image upload (`file`); converts 4-channel PNGs to RGB (`200`), rejects non-image/oversized/corrupt files (`422`), and returns `{breed, species, confidence, top_3, decision, model_version}`.

### BentoML (Batchable Runner)
```bash
# Register the production model in the local BentoML model store
uv run python serving/save_model.py
uv run bentoml models list

# Serve the batchable BentoML service locally
uv run bentoml serve serving.service:PetBreedService
```

---

## CI/CD & Quality Gate

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request to `main`:
1. **Lint:** `uv run ruff check ...` across `src/` and `tests/`.
2. **Test Suite:** `uv run pytest -v` (data integrity, calibration, selective abstention, confusion matrix, MLflow registry, FastAPI validation, BentoML serving, ONNX 200-image parity, and train-vs-serve logit parity within `1e-4`).
3. **Top-1 Quality Gate:** `uv run quality-gate --min-top1 0.90` fails the pipeline if the production model's recorded top-1 accuracy drops below the `0.90` baseline.
4. **Docker Build & Push:** Builds `Dockerfile` and pushes to Docker Hub on `main` when registry secrets are configured.

---

## Day 10 Benchmarks — Baseline Load Test & CPU Inference (ONNX Runtime / OpenVINO)

**Hardware & Software Configuration:**
- **CPU:** Intel Core i5-4590 @ 3.30 GHz (4 cores / 4 threads, 8 GB RAM, Windows 10)
- **Software:** Python `3.12.0`, PyTorch `2.14.0+cpu`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, OpenVINO `2026.4.1`, Locust `2.47.0`

### FastAPI Baseline Load Test (`reports/locust_fastapi.html`)
Executed headless (`4` users, spawn rate `2/s`, `25s` duration) against `uvicorn pet_breed_classification.api.app:app`:

| Endpoint | Requests | Failures | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Req/s |
|---|---|---|---|---|---|---|---|
| `GET /health` | 6 | 0 (0.00%) | 58 | 66 | 170 | 170 | 0.96 |
| `POST /predict` | 44 | 0 (0.00%) | 179 | 180 | 290 | 400 | 7.03 |
| **Aggregated** | **50** | **0 (0.00%)** | **165** | **170** | **290** | **400** | **7.99** |

### ONNX Export, Parity & CPU Inference (`batch_size=1`, `reports/cpu_benchmark_day10.json`)
- **200-Image PyTorch vs ONNX Parity (`val` split):** `max_abs_diff = 9.06e-06` (`≤ 1e-4`), `mean_abs_diff = 8.91e-07` (**PASSED**)

| Backend | Hardware | Size (MB) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) |
|---|---|---|---|---|---|---|
| PyTorch CPU | Intel i5-4590 (4C CPU) | 90.27 | 92.59 | 99.42 | 107.19 | 10.85 |
| ONNX Runtime CPU | Intel i5-4590 (4C CPU) | 89.89 | 33.68 | 36.18 | 38.64 | 30.98 |
| OpenVINO CPU | Intel i5-4590 (4C CPU) | 89.89 | 38.56 | 44.71 | 45.94 | 26.17 |

---

## Day 11 Benchmarks — Structured Pruning & INT8 PTQ (CPU) + Colab T4 Setup

**Hardware & Software Configuration:**
- **CPU:** Intel Core i5-4590 @ 3.30 GHz (4 cores / 4 threads, 8 GB RAM, Windows 10)
- **Software (CPU):** Python `3.12.0`, PyTorch `2.14.0+cpu`, ONNX Runtime `1.32.0`
- **GPU (Colab T4):** NVIDIA Tesla T4 (`15360 MiB`), Linux `6.6.159+`, Python `3.13.16`, TensorRT `11.5.0.63` (strongly typed FP16 ONNX → `model.plan`, dynamic batch `min=1, opt=8, max=16`; `tritonserver` unavailable in Colab so Triton/Locust was skipped and direct CUDA `execute_async_v3` was benchmarked — `reports/trt_benchmark.json`).

| Variant | Hardware | Eval Split | Top-1 | Top-1 Delta | Size (MB) | p50 (ms) | p95 (ms) | Throughput (img/s) |
|---|---|---|---|---|---|---|---|---|
| Baseline FP32 (PyTorch) | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.9062 | — | 90.27 | 92.59 | 99.42 | 10.85 |
| Baseline FP32 (ORT) | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.9062 | — | 89.89 | 33.68 | 36.18 | 30.98 |
| Structured Pruning (30% L2 `Conv2d`, uncalibrated) | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.0237 | -0.8825 | 90.27 | 77.85 | 83.64 | 12.62 |
| Physical Pruning (25% bottleneck + BN + 3ep FT) | Colab x86_64 (2 vCPU) | `test` (3,669) | 0.8942 | -0.0120 | 62.45 | 102.62 | 119.33 | 9.62 |
| INT8 Static PTQ (`QUInt8` + `MinMax`, all ops) | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.3565 | -0.5497 | 22.98 | 24.11 | 25.68 | 41.07 |
| INT8 Static PTQ (`QInt8` + `Percentile`, excl. stem/head) | Colab x86_64 (2 vCPU) | `test` (3,669) | 0.9041 | -0.0021 | 23.22 | 87.21 | 125.06 | 10.24 |
| TensorRT FP16 (`batch=1`, `execute_async_v3`) | NVIDIA Tesla T4 (GPU) | `test` (3,669) | 0.9060 | -0.0002 | 45.27 | 2.039 | 3.888 | 408.19 |
| TensorRT FP16 (`batch=8`, `execute_async_v3`) | NVIDIA Tesla T4 (GPU) | `test` (3,669) | 0.9060 | -0.0002 | 45.27 | 4.396 | 4.508 | 1,822.96 |

- **Honest observations (`reports/day11_cpu_optimization.json` & `reports/cpu_optimization.json`):**
  - *Initial uncalibrated pruning (`0.0237`):* One-shot 30% L2 channel zeroing across all `Conv2d` layers without BN recalibration or fine-tuning kept dense shapes (`90.27 MB`) and broke residual/BN stats.
  - *Physical bottleneck pruning + BN + 3ep FT (`0.8942`):* Physically slicing internal `Bottleneck` channels (`16.29M` vs `23.58M` params, `-30.93%`) reduced size to `62.45 MB` and recovered accuracy within `-0.0120` of FP32.
  - *Initial `QUInt8` + `MinMax` PTQ (`0.3565`):* Asymmetric `QUInt8` activations + `MinMax` + quantizing stem/head clipped logit dynamic range.
  - *Symmetric `QInt8` + `Percentile` PTQ (`0.9041`):* Selected on `val` (`0.9365` vs `0.7114` `MinMax_all`, `0.8221` `MinMax_excl`/`Entropy_excl`), shrinking size `3.87×` (`23.22 MB`) with only `-0.0021` `test` Top-1 loss. *(Note: Colab latency rows were measured on a 2-vCPU VM, not comparable to the 4-core i5-4590 column.)*
