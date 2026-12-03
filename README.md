# Pet Breed Classification — End-to-End MLOps System

A production-oriented computer vision MLOps service built on the **Oxford-IIIT Pet** dataset (37 cat and dog breeds, ~7,349 images). Designed for a pet-care marketplace, the service predicts pet breeds with **temperature-scaled calibrated confidence** and returns an explicit `"uncertain"` abstention decision when confidence falls below the calibrated threshold.

---

## Key Highlights

* **Reproducible Data Foundation:** Deterministic `train`/`val`/`test` splits (`SPLIT_SEED = 42`), sorted 37-class `label_map.json`, JSON manifests, and a 6-type × 3-severity synthetic corruption suite orchestrated via DVC (`dvc.yaml`).
* **Multi-Backbone Experiment Tracking & Registry:** 5 MLflow runs across 3 backbones (`resnet50`, `resnet18`, `mobilenet_v3_small`), temperature scaling calibration (`ECE: 0.0547 → 0.0369`), and `PetBreedClassifier@production` registered in MLflow.
* **Production Serving & CI/CD:** FastAPI (`/predict`, `/health`, `/metrics`) with PyTorch `.pt` + MLflow `@production` resolution locally and an ONNX Runtime-only (`PET_BREED_ONNX_ONLY=1`) multi-stage `Dockerfile` serving the baked-in `models/resnet50_best.onnx` (`v1`) without runtime `@production` resolution or `torch`, BentoML adaptive-batching `PetBreedService`, `docker-compose.yml`, and a green GitHub Actions CI/CD pipeline (`uv sync --locked`, Ruff lint/format, `pytest --cov`, `gdown` + SHA-256 ONNX verification, ONNX-validated `quality-gate`, live Docker `/health` + `/predict` smoke test, and Docker Hub push).
* **Inference Optimization & Hardware-Labeled Benchmarks:** ONNX Runtime & OpenVINO CPU acceleration, physical ResNet-50 bottleneck channel pruning (`-30.93%` params, `62.45 MB`), symmetric `QInt8` static PTQ (`23.22 MB`, `0.9041` Top-1), and TensorRT 11.5 FP16 on NVIDIA Tesla T4 (`45.27 MB`, `3.888 ms` p95 at `batch=1`, `1,822.96 img/s` at `batch=8`).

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

## Architecture & System Workflow

```mermaid
flowchart TB
    subgraph S1["1. Data Foundation & DVC"]
        A["Oxford-IIIT Pet (7,349 imgs)"] --> B["Deterministic Splits (seed=42) & Manifest"]
        B --> C["6x3 Synthetic Corruptions (66,042 imgs)"]
    end
    subgraph S2["2. Training, Calibration & Registry"]
        B --> D["ResNet-50 / 18 / MobileNetV3 (MLflow)"]
        D --> E["Temp Scaling (T=0.7726) & Abstention (0.3481)"]
        E --> F["PetBreedClassifier@production (v1)"]
    end
    subgraph S3["3. Serving & CI/CD"]
        F --> G["FastAPI (/predict, /health, /metrics) & BentoML"]
        G --> H["GitHub Actions (Ruff, pytest, ONNX Gate, Docker Hub)"]
    end
    subgraph S4["4. Optimization Matrix"]
        F --> I["ORT / OpenVINO CPU & TensorRT 11.5 FP16"]
        F --> J["Pruning, INT8 PTQ, FX QAT & KD MobileNetV3"]
    end
    subgraph S5["5. Monitoring, Drift & Canary"]
        C --> K["Batch Scoring & Drift Scorecard (50 folds)"]
        G --> L["Nginx 95/5 Canary -> Prometheus & 3-Panel Grafana"]
        K --> M["Two-Tier Airflow DAG (Alert vs Retrain + Gate)"]
    end
```

* **Implemented (Phases A–F):** Data foundation, modeling & calibration, MLflow registry & local cache resolver, FastAPI (`/predict`, `/health`, `/metrics`) + BentoML + Docker Compose (Nginx 95/5 canary, Prometheus, 3-panel Grafana), CI/CD + Docker Hub push, ONNX/OpenVINO CPU, physical pruning, symmetric INT8 PTQ, FX QAT, KD MobileNetV3-Small, TensorRT 11.5 FP16, 50-fold drift scorecard, Evidently report, two-tier Airflow DAG, and [Submission Report](docs/submission_report.md).
* **Known Limitations (Honesty Clause):** The slim Docker API image runs with `PET_BREED_ONNX_ONLY=1` serving the baked-in `models/resnet50_best.onnx` (`v1`) and no longer resolves `@production` from MLflow at runtime (local `uv sync` still supports MLflow `@production` + `.pt` serving); `api-canary` currently serves the same `v1` model for routing validation; live NVIDIA Triton serving (`locust_trt.html`) remains pending on a dedicated non-Colab GPU host.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Data & Versioning** | DVC, `torchvision.datasets.OxfordIIITPet`, Pillow, JSON manifests |
| **Training & Calibration** | PyTorch, torchvision, MLflow Tracking & Model Registry, Temperature Scaling |
| **Serving & Packaging** | FastAPI, Pydantic, Uvicorn, BentoML (`batchable=True`), Docker, Docker Compose |
| **Optimization & Runtimes** | ONNX, ONNX Runtime (`CPUExecutionProvider` & static QDQ PTQ), OpenVINO, TensorRT 11.5 |
| **Testing & CI/CD** | pytest, Ruff, Locust, GitHub Actions |

---

## Experiment & Benchmark Results

### 1. Multi-Backbone Training (MLflow `pet-breed-classification`)

| Backbone | Epochs | Best Val Top-1 | Val Macro-F1 | Val ECE | Status |
|---|---|---|---|---|---|
| `resnet50` *(Production)* | 20 | **0.9474** | 0.9170 | 0.0482 | Registered `PetBreedClassifier@production` (v1) |
| `resnet18` | 20 | 0.9274 | 0.9169 | 0.0182 | Logged |
| `resnet18` | 10 | 0.9292 | 0.9130 | 0.0173 | Logged |
| `mobilenet_v3_small` | 20 | 0.8621 | 0.8508 | 0.0561 | Logged |
| `mobilenet_v3_small` | 10 | 0.8457 | 0.8339 | 0.0320 | Logged |

### 2. Calibration & Selective Abstention (`resnet50`, `models/resnet50_best_calibration.json`)

| Metric | Value | Notes |
|---|---|---|
| **Temperature (`T`)** | `0.7726` | Fitted on validation fold |
| **ECE (Before → After)** | `0.0547 → 0.0369` | Reliability diagram: [`reports/calibration.png`](reports/calibration.png) |
| **Abstention Threshold** | `0.3481` | Target selective accuracy: `0.95` |
| **Coverage** | `99.27%` (`0.9927`) | Fraction of predictions accepted |
| **Selective Accuracy** | `95.06%` (`0.9506`) | Accuracy on accepted predictions |
| **Overall Val Accuracy** | `94.74%` (`0.9474`) | Confusion matrix: [`reports/confusion_matrix.png`](reports/confusion_matrix.png) |

### 3. FastAPI Baseline Load Test ([`reports/locust_fastapi.html`](reports/locust_fastapi.html))

Executed headless (`4` users, spawn rate `2/s`, `25s`) against `uvicorn` on **Intel Core i5-4590 @ 3.30 GHz (4C CPU, 8 GB RAM, Windows 10)**:

| Endpoint | Requests | Failures | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Req/s |
|---|---|---|---|---|---|---|---|
| `GET /health` | 6 | 0 (0.00%) | 58 | 66 | 170 | 170 | 0.96 |
| `POST /predict` | 44 | 0 (0.00%) | 179 | 180 | 290 | 400 | 7.03 |
| **Aggregated** | **50** | **0 (0.00%)** | **165** | **170** | **290** | **400** | **7.99** |

### 4. CPU Inference & Optimization Benchmarks

* **200-Image PyTorch vs ONNX Parity (`val` split):** `max_abs_diff = 9.06e-06` (`≤ 1e-4`), `mean_abs_diff = 8.91e-07` (**PASSED**).
* **Hardware labels are kept strictly separated** (4-core local `Intel i5-4590` vs Colab 2-vCPU `x86_64` VM vs Colab `Tesla T4` GPU).

| Variant | Hardware | Eval Split | Top-1 | Top-1 Delta | Size (MB) | p50 (ms) | p95 (ms) | Throughput |
|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 (Baseline) | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.9062 | — | 90.27 | 92.59 | 99.42 | 10.85 img/s |
| ONNX Runtime FP32 | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.9062 | — | 89.89 | 33.68 | 36.18 | 30.98 img/s |
| OpenVINO FP32 | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.9062 | — | 89.89 | 38.56 | 44.71 | 26.17 img/s |
| Structured Pruning *(initial failed: 30% zeroing, no BN/FT)* | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.0237 | -0.8825 | 90.27 | 77.85 | 83.64 | 12.62 img/s |
| **Physical Pruning** *(25% bottleneck + BN + 3ep FT)* | Colab x86_64 (2 vCPU) | `test` (3,669) | **0.8942** | -0.0120 | **62.45** | 102.62 | 119.33 | 9.62 img/s |
| INT8 PTQ *(initial failed: `QUInt8` + `MinMax`, all ops)* | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.3565 | -0.5497 | 22.98 | 24.11 | 25.68 | 41.07 img/s |
| **INT8 PTQ** *(symmetric `QInt8` + `Percentile`, excl. stem/head)* | Colab x86_64 (2 vCPU) | `test` (3,669) | **0.9041** | -0.0021 | **23.22** | 87.21 | 125.06 | 10.24 img/s |
| **INT8 QAT** *(FX QDQ ONNX, 4ep T4 FT)* | Intel i5-4590 (4C CPU) | `test` (3,669) | **0.9226** | **+0.0164** | 90.60 | 90.28 | 168.49 | 10.00 img/s |
| **Distilled MobileNetV3-Small** *(20ep KD, `val=0.8984`)* | Intel i5-4590 (4C CPU) | `test` (3,669) | 0.8493 | -0.0569 | **5.94** | **1.47** | **4.69** | **533.42 img/s** |
| **TensorRT 11.5 FP16** (`batch=1`, `execute_async_v3`) | NVIDIA Tesla T4 (GPU) | `test` (3,669) | **0.9060** | -0.0002 | **45.27** | 2.039 | 3.888 | 408.19 img/s |
| **TensorRT 11.5 FP16** (`batch=8`, `execute_async_v3`) | NVIDIA Tesla T4 (GPU) | `test` (3,669) | **0.9060** | -0.0002 | **45.27** | 4.396 | 4.508 | 1,822.96 img/s |

#### INT8 Validation Ablation (`val` split, `551` images, `64` calibration images)

| Candidate | Calibration | Excluded Nodes | Val Top-1 | Mean Logit Diff (32 imgs) | Cosine Sim |
|---|---|---|---|---|---|
| `qint8_minmax_all` | `MinMax` | `[]` | 0.7114 | 0.9737 | 0.9534 |
| `qint8_minmax_excl` | `MinMax` | `["/conv1/Conv", "/fc/Gemm"]` | 0.8221 | 0.6306 | 0.9721 |
| `qint8_entropy_excl` | `Entropy` | `["/conv1/Conv", "/fc/Gemm"]` | 0.8221 | 0.6306 | 0.9721 |
| **`qint8_percentile_excl`** *(selected)* | **`Percentile`** | **`["/conv1/Conv", "/fc/Gemm"]`** | **0.9365** | **0.1225** | **0.9990** |

* **Honest notes on negative/regressed rows:**
  * *Initial uncalibrated pruning (`0.0237`):* `torch.nn.utils.prune.ln_structured` zeroed 30% of channels across all `Conv2d` layers without removing tensors (`90.27 MB`) or recalibrating `BatchNorm2d` stats, collapsing accuracy. Physical bottleneck slicing (`16.29M` vs `23.58M` params, `-30.93%`) + `train`-only BN recalibration + 3-epoch T4 fine-tuning restored accuracy to `0.8942` (`62.45 MB`).
  * *Initial `QUInt8` + `MinMax` PTQ (`0.3565`):* Asymmetric `QUInt8` activations across residual `Add` and stem/head layers clipped logit range. Switching to symmetric `QInt8` + `Percentile` + excluding `/conv1/Conv` and `/fc/Gemm` recovered `test` Top-1 to `0.9041` (`-0.0021` delta) at `23.22 MB` (`3.87×` smaller).

---

## Installation & Setup

### Prerequisites
* Python `>= 3.12`, [`uv`](https://docs.astral.sh/uv/) package manager, and Docker / Docker Compose (for containerized serving).

### Windows (PowerShell) & Linux (Bash)
```bash
# Clone repository
git clone https://github.com/alyalsayed/Pet-Breed-Classification.git
cd Pet-Breed-Classification

# Create virtual environment and install all dependencies
uv sync

# Verify CLI entry points are available
uv run pytest --version
```
*(On Windows, if `.venv` was previously created under WSL/Linux, `uv run` automatically recreates it cleanly for Windows.)*

---

## API Usage & Serving

### 1. FastAPI (`http://localhost:8000`)
Start locally without Docker:
```bash
uv run serve
```
* **`GET /health`** → `{"status": "healthy", "model_version": "v1", "num_classes": 37}`
* **`POST /predict`** → Multipart upload (`file`):
  ```bash
  curl -X POST http://localhost:8000/predict -F "file=@data/raw/oxford-iiit-pet/images/Abyssinian_1.jpg"
  ```
  Example response:
  ```json
  {
    "breed": "Abyssinian",
    "species": "cat",
    "confidence": 0.9974,
    "top_3": [
      {"breed": "Abyssinian", "confidence": 0.9974},
      {"breed": "chihuahua", "confidence": 0.0006},
      {"breed": "Bengal", "confidence": 0.0006}
    ],
    "decision": "accepted",
    "model_version": "v1"
  }
  ```
  * Non-image MIME types, empty files, corrupt payloads, or files `> 10 MB` return `422`. 4-channel PNGs (`RGBA`) are converted to `RGB` and return `200`.

### 2. BentoML (Adaptive Batching)
```bash
uv run python serving/save_model.py
uv run bentoml models list
uv run bentoml serve serving.service:PetBreedService --port 3000
```

### 3. Docker Hub Prebuilt Image
Verified CI/CD builds (`Run #30`) push `latest` and `sha-<short>` tags to Docker Hub:
```bash
docker pull <DOCKERHUB_USERNAME>/pet-breed-classification-api:latest
docker run -d --name pet-breed-api -p 8000:8000 <DOCKERHUB_USERNAME>/pet-breed-classification-api:latest
curl -fsS http://127.0.0.1:8000/health
```

### 4. CI/CD Pipeline (`.github/workflows/ci.yml`)
Verified passing in **Run #30** (`e2d5c25`) on `main`:
1. **Hardened Runner:** `permissions: contents: read`, `concurrency` cancellation, `timeout-minutes: 20`, pinned `uv` (`0.13.9`), and `uv sync --locked`.
2. **Lint & Format:** `uv run ruff check .` and scoped `uv run ruff format --check ...`.
3. **ONNX Verification:** Downloads `models/resnet50_best.onnx` via `gdown` (with `actions/cache@v4`), verifies **SHA-256**, and passes the artifact (`actions/upload-artifact@v4`) to the `docker` job.
4. **Unit & Serving Tests:** `uv run pytest -v -m "not integration" --cov=pet_breed_classification --cov-report=term-missing` (`98 passed`; integration tests requiring DVC images/weights run locally).
5. **ONNX Quality Gate:** `uv run quality-gate --min-top1 0.90 --onnx-path models/resnet50_best.onnx`.
6. **Docker Smoke Test & Push:** Builds with `load: true`, polls `/health`, sends a `/predict` JPEG request, and pushes `latest` + `sha-<short>` (`docker/metadata-action@v5`) using `vars.DOCKERHUB_USERNAME` and `secrets.DOCKERHUB_TOKEN`.

---

## Artifact Storage Policy

| Storage Layer | Tracked / Stored Artifacts | Rationale |
|---|---|---|
| **Git (GitHub)** | `src/`, `tests/`, `serving/`, `scripts/`, `docs/`, `reports/`, `dvc.yaml`, `dvc.lock`, `data/processed/{label_map.json, manifest.json, corrupted_manifest.json, splits/*.txt}`, `models/resnet50_best_calibration.json`, `models/resnet50_best_transform.json` | Source code, tests, small JSON metadata/sidecars (~1 KB), and reproducible reports/configs. |
| **DVC** | `data/raw/oxford-iiit-pet/`, `data/processed/corrupted/` | Large image datasets (~4.2 GB total across raw + 66k corrupted images). |
| **MLflow (`mlflow.db` / `mlruns/`)** | Training runs, hyperparameters, metrics, `PetBreedClassifier@production` registry | Local experiment tracking & model registry state (`.gitignore`d). |
| **Local / Colab / Google Drive** | `models/*.pt`, `models/*.onnx`, `serving/triton/.../model.plan` | Large binary weights (`23–100 MB` each) excluded from Git via `/models/*` and `*.plan`. |

---

## Testing & Benchmarking Instructions

```bash
# Lint codebase
uv run ruff check --select E9,F63,F7,F82,F841,W191,E711,E712,E721,E722,E401,E701,E702,E703,E741 src tests serving scripts

# Run full test suite (or fast optimization unit tests)
uv run pytest -q
uv run pytest tests/test_optimization.py -q

# Run Top-1 CI quality gate
uv run quality-gate --min-top1 0.90

# Run ONNX export, 200-image parity, and CPU benchmarks
uv run cpu-benchmark --num-images 200 --num-runs 60

# Batch score >= 1,000 images, run drift checks, detector scorecard & Evidently report
uv run batch-score --split test --num-images 1000 --tag clean_ref
uv run drift-scorecard --sample-per-slice 100
uv run evidently-report --ref-tag clean_ref --cur-tag current
```

---

## Documentation Links

* [Final Submission Report & Limitations (`docs/submission_report.md`)](docs/submission_report.md)
* [Serving & CI/CD Architecture (`docs/serving_and_ci_cd.md`)](docs/serving_and_ci_cd.md)
* [Optimization & Benchmarks Guide (`docs/optimization_and_benchmarks.md`)](docs/optimization_and_benchmarks.md)
* [Data Foundation & Corruption Suite (`data/README.md`)](data/README.md)
* [Colab T4 TensorRT 11.5 GPU Guide (`docs/colab_trt_gpu_guide.md`)](docs/colab_trt_gpu_guide.md)
* [Colab T4 Pruning Fine-Tuning & INT8 PTQ Guide (`docs/colab_optimization_guide.md`)](docs/colab_optimization_guide.md)
* [Benchmark Reports (`reports/`)](reports/)

---

## Limitations & Prioritized Next Steps

* **Current Limitations:**
  * *NVIDIA Triton (`tritonserver`):* Config (`serving/triton/model_repository/pet_breed_trt/config.pbtxt`) and `tests/locustfile_triton.py` are ready, but `tritonserver` is unavailable in Google Colab (no nested Docker), so live Triton serving and `reports/locust_trt.html` remain pending.
  * *DVC Lock Paths:* `dvc.lock` still records pre-refactor module paths (`src/pet_breed_classification/data.py`, etc.). Safe fix on Linux/WSL: `dvc commit --force` to refresh dependency hashes against existing outputs without re-downloading data.
* **Prioritized Next Development Plan:**
  1. **Live Monitoring & Canary Verification:** Start Docker Desktop and run `docker compose up -d --build` to verify Nginx 95/5 canary traffic (`:8080`), Prometheus `/metrics` scraping (`:9090`), and the 3-panel Grafana dashboard (`:3000`).
  2. **Phase F — Day 15 (Final Polish & Submission):** Refresh `dvc.lock`, add full 5-session architecture diagram, and complete final verification.

---

## Monitoring, Drift Scorecard & Canary Rollout (Phase E)

* **Drift Scorecard ([`reports/detector_scorecard.json`](reports/detector_scorecard.json)):**
  * Validated across `50` strictly disjoint clean `test` batches (`n = 60`, `ref = 669`, `3,000` non-reference IDs) and all `18` corruption slices (`3,669` images each) using frozen validation-calibrated thresholds (`mmd2 >= 0.00989`, `domain_auc >= 0.5913`, `pixel_min_ks >= 0.2801` with Bonferroni `p < 0.01/3`, `confidence_min_ks >= 0.2968`):
    * **Clean False Alarms:** `0/50` (`0.0000`, Wilson 95% CI `[0.0000, 0.0713]`) across all detectors.
    * **Input Drift Detection (`18/18` slices):** `100%` across all corruption types/severities.
    * **Retraining Trigger (`retraining_recommended` majority `>= 0.50` at `<= -2.0 pp`):** `10/14` harmful shifts caught (`downscale_upscale` s1–s3, `gaussian_blur` s2–s3, `jpeg_compression` s1–s3, `motion_blur` s2–s3), `0/4` false positives, `4/14` missed (`brightness_up` s2/s3, `gaussian_blur` s1, `motion_blur` s1 — all caught `50/50` by `input_drift_detected` for alert + labeled evaluation).
  * **Limitations:** Frozen thresholds apply specifically to `batch_size = 60` against `ref_size = 669`; re-calibrate on clean `val` if batch or reference sizes change.
* **Canary Rollout Stages (`serving/nginx/canary.conf`):**
  1. **Stage 1 (5/95 Canary):** `api` (`weight=95`) vs `api-canary` (`weight=5`, currently serving the same `@production` `v1` model for routing validation) on `:8080` with `X-Served-By` header; monitor p95 latency, `pet_breed_abstention_rate`, and drift gauges (verified with a demo `downscale_upscale_s2` snapshot in `reports/latest_drift.json`).
  2. **Stage 2 (25/75 → 50/50):** Increase canary weight if error rate `== 0%` and p95 latency stays within baseline.
  3. **Stage 3 (100% Promotion / Instant Rollback):** Shift `weight=100` to candidate, or revert `weight=100` to stable `api` if `pet_breed_abstention_rate` or latency spikes.
