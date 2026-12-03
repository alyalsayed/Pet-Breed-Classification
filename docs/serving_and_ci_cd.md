# Serving & CI/CD Architecture

This guide documents the implemented serving stack (FastAPI, BentoML, Docker, Docker Compose) and the hardened GitHub Actions CI/CD pipeline.

---

## 1. FastAPI Serving & ONNX Runtime CPU Fallback

* **Application:** `src/pet_breed_classification/api/app.py`, `routes.py`, `schemas.py`, `dependencies.py`
* **Endpoints:**
  * `GET /health` → `{"status": "healthy", "model_version": "v1", "num_classes": 37}`
  * `POST /predict` → Accepts multipart `file` upload (rejects non-image MIME types, empty files, corrupt payloads, or files `> 10 MB` with `422`; converts 4-channel PNGs to `RGB` and returns `200`).
* **Dual-Backend Model Loading (`load_api_state`):**
  1. **PyTorch Primary Path:** When `models/resnet50_best.pt` (or MLflow `@production` `.pt` weights) exists, loads ResNet-50 in `eval()` mode.
  2. **ONNX Runtime CPU Fallback:** When `.pt` weights are absent and `models/resnet50_best.onnx` is present (e.g., inside the production Docker image), wraps `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` in `_OnnxRuntimeModelWrapper`. Both paths share `features.get_eval_transform()` and calibrated temperature scaling (`T = 0.7726`, threshold `0.3481`).

---

## 2. BentoML Adaptive Batching (`serving/`)

* **Model Registration:** `serving/save_model.py` saves the resolved `@production` model (`pet_breed_classifier`) and safe `weights.pt` state dict into the local BentoML store.
* **Service:** `serving/service.py` (`PetBreedService`) exposes `/health` and a batchable `/predict` endpoint (`batchable=True`, `max_batch_size=16`, `max_latency_ms=50`).

---

## 3. Docker & Docker Compose

* **`Dockerfile`:** Multi-stage CPU build on `python:3.12.6-slim-bookworm`, installing dependencies with `uv sync --frozen --no-dev --no-install-project`, running as non-root `appuser` on port `8000`, and copying `models/resnet50_best.onnx`, `models/resnet50_best_calibration.json`, and `models/resnet50_best_transform.json` into `/app/models/`.
* **`docker-compose.yml`:** Starts `mlflow` (`:5000`), `api` (`:8000`), `api-canary`, `nginx` (`:8080`, 95/5 canary via `serving/nginx/canary.conf` with `X-Served-By`), `prometheus` (`:9090`, scraping `/metrics`), and `grafana` (`:3000`, provisioned 3-panel dashboard `monitoring/grafana/dashboards/pet_breed_monitoring.json`), all with explicit `mem_limit` caps.
* **Airflow Two-Tier Drift DAG (`dags/drift_retraining_dag.py`):** Branches on `reports/latest_drift.json` (`input_drift_detected` → `alert_and_labeled_eval`; `retraining_recommended` → `trigger_retrain` with quality gate `candidate_top1 >= production_top1 - 0.01`).

---

## 4. GitHub Actions CI/CD (`.github/workflows/ci.yml`)

Verified passing in **Run #30** (`e2d5c25`):

1. **Security & Hardening:** `permissions: contents: read`, `concurrency` (`cancel-in-progress: true`), `timeout-minutes: 20` per job, pinned `uv` (`0.13.9`), and `uv sync --locked`.
2. **`test` Job (`Lint & Test Suite`):**
   * Runs `uv run ruff check .` and scoped `ruff format --check`.
   * Caches (`actions/cache@v4`) and downloads `models/resnet50_best.onnx` from Google Drive (`gdown`), verifying **SHA-256** (`bde5ed67c978c8fb260f071970a4763a952b01705d978acb416cf2ca46fcb8ad`).
   * Runs `uv run pytest -v -m "not integration" --cov=pet_breed_classification --cov-report=term-missing` (`86 passed`, `11` integration tests deselected).
   * Runs `uv run quality-gate --min-top1 0.90 --onnx-path models/resnet50_best.onnx` (validates ONNX graph + finite `(1, 37)` ORT CPU logits + calibration `overall_accuracy >= 0.90`).
   * Uploads validated ONNX model via `actions/upload-artifact@v4`.
3. **`docker` Job (`Build, Smoke Test & Push Docker Image`):**
   * Downloads validated ONNX artifact and re-verifies SHA-256.
   * Builds image with `load: true` and `docker/metadata-action@v5` tags (`latest` on `main`, `sha-<short>`).
   * Starts container, polls `/health` (up to 60s), sends a `/predict` JPEG request, and prints container logs on failure.
   * Logs in (`vars.DOCKERHUB_USERNAME` + `secrets.DOCKERHUB_TOKEN`) and pushes to Docker Hub on `push` events.
