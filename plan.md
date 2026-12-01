# Pet Breed Classification — MLOps Master Execution Guide
**Track C · Computer Vision · ITI × MLOps MENA Community**

> **Deadline: 15 days from Sunday, Sept 27, 2026 → Submission due Monday, Oct 12, 2026**
> This document is your single source of truth. Update the checklist daily. If a day slips, absorb the slip the next day — do not let it cascade past Day 12 (your buffer zone).

---

## 1. Project Overview

**Business framing:** A pet-care marketplace (Egypt/KSA/UAE) needs a service that takes a user-uploaded pet photo and returns a breed prediction *with a calibrated confidence*, abstaining ("uncertain") rather than guessing when unsure — because a confidently wrong breed drives bad downstream recommendations (food, vet content, adoption matches).

**Dataset:** Oxford-IIIT Pet (37 breeds, ~7,349 images, ~200/class). Ships via `torchvision.datasets.OxfordIIITPet(download=True)`.

**Why this is harder than it looks:** The model trains in an afternoon. The other 14 days are pure MLOps engineering — data versioning, calibration, serving, five optimization techniques, drift detection with *ground-truth* corruption labels, and a closed retraining loop.

**Core technical requirements (non-negotiable, from the rubric):**
- Realistic, corrupted, DVC-versioned dataset (you build the drift yourself)
- ≥5 MLflow runs across ≥3 backbones (ResNet-50, ResNet-18, MobileNetV3-Small)
- Temperature-scaled, calibrated confidence + abstention (`"uncertain"` decision field)
- FastAPI `/predict` served via BentoML, with a train/serve preprocessing-parity test (logits agree to 1e-4)
- Full Module 4 optimization matrix: pruning, INT8 PTQ, QAT, distillation, TensorRT FP16 — one benchmark table
- ONNX Runtime + OpenVINO CPU path (mandatory)
- Two drift detectors (embedding-based + cheap statistical) scored against your own corruption ground truth
- Closed retraining loop: drift alert → Airflow DAG → fine-tune → quality gate → promote/reject, with a demonstrated triggered run
- CI/CD: lint → test → docker build → push, with a top-1 quality gate
- Docker + docker-compose, `/health` endpoint, exactly 3 README run-commands

**Golden rule:** Freeze the model by end of Day 4–5 (Week 2 max). Every rubric point after that comes from engineering, not accuracy. Do not chase the 4 genuinely-confusable breed pairs with more training — that's a report finding (confusion matrix + abstention threshold), not a training problem.

---

## 2. 15-Day Execution Plan

**Assumption:** ~4–6 focused hours/day, GPU access via Colab T4 for Sessions/training-heavy days. Weekend days (Oct 3–4, Oct 10–11 if applicable) get lighter loads — adjust to your actual calendar but keep total hour budget.

| Day | Date (2026) | Focus | Key Outputs |
|---|---|---|---|
| **1** | Sep 27 (Sun) | **Setup + Data Foundation** | Repo scaffold (`src/` + `pyproject.toml`), download Oxford-IIIT Pet, fix trainval/test split, carve validation fold (fixed seed), commit index files |
| **2** | Sep 28 (Mon) | **Manifest + Label Map** | Build `data/manifest.py` → JSON manifest per schema, sorted committed label map (37 entries), validation tests (paths exist, no split leakage, min 50 img/class) |
| **3** | Sep 29 (Tue) | **Corruption Suite** | `data/corruptions.py`: blur, brightness ±, JPEG q30, downscale/upscale, motion blur × 3 severities. Generate corrupted test copies. DVC-track everything, wire `dvc.yaml` stages |
| **4** | Sep 30 (Wed) | **Training Pipeline v1** | Baseline ResNet-50 transfer learning, ImageNet-normalized transform exported alongside weights, MLflow tracking server up, first run logged |
| **5** | Oct 1 (Thu) | **Multi-Backbone Runs + Freeze Model** | ≥5 MLflow runs across ResNet-50 / ResNet-18 / MobileNetV3-Small (top-1, macro-F1, ECE). **Pick final architecture. Do not touch training after today.** |
| **6** | Oct 2 (Fri) | **Calibration** | Temperature scaling on validation fold, reliability diagrams before/after (`/reports/calibration.png`), set abstention threshold, log temperature to MLflow |
| **7** | Oct 3 (Sat) | **Model Registry + API Skeleton** | Register best model → Production in MLflow registry. FastAPI `/predict` + `/health`, Pydantic validation (reject non-image/oversized/4-channel PNG → correct status codes, never 500) |
| **8** | Oct 4 (Sun) | **Preprocessing Parity Test + BentoML** | Write and pass the train-vs-serve logit agreement test (1e-4). Wrap model in BentoML batchable Runner, `bentoml serve` working locally |
| **9** | Oct 5 (Mon) | **Docker + CI/CD** | Dockerfile, docker-compose (port 8000), 3-command README run instructions. GitHub Actions: lint → test → docker build → push, top-1 quality gate wired |
| **10** | Oct 6 (Tue) | **Load Testing + ONNX/OpenVINO** | Locust baseline report (`/reports/locust_fastapi.html`). Export ONNX, parity test (200 images, 1e-4). Stand up ONNX Runtime + OpenVINO CPU paths, record p95 |
| **11** | Oct 7 (Wed) | **TensorRT + Optimization Sweep Pt. 1** | TensorRT FP16 engine on Triton (dynamic batching, Colab T4 documented). Structured pruning + INT8 PTQ with calibration set (`model_int8.onnx`) |
| **12** | Oct 8 (Thu) | **Optimization Sweep Pt. 2 + Benchmark Table** | QAT run (compare vs PTQ), ResNet-50 → MobileNetV3 distillation. Assemble final benchmark table (top-1 × p95 × size × hardware) — explain every regressed row |
| **13** | Oct 9 (Fri) | **Monitoring + Drift Detectors** | Batch scoring (≥1,000 imgs), embedding drift (MMD/domain classifier), pixel-statistics detector, Evidently report, Prometheus `/metrics`, Grafana (≥3 panels), detector scorecard vs your corruption ground truth |
| **14** | Oct 10 (Sat) | **Retraining Loop + Canary + Buffer** | Wire drift alert → Airflow DAG → fine-tune → quality gate → promote/reject. Demonstrate one triggered run. nginx canary config (5/95). **This is your buffer day — absorb any slippage here first** |
| **15** | Oct 11 (Sun) | **Report, Diagrams, Final Polish, Submit** | Architecture diagram (all 5 sessions), honesty-clause writeup for every technique, full checklist pass, screenshots collected, final `dvc status` clean, submit **by Oct 12** |

**Two structural rules:**
1. **No new modeling work after Day 5.** If you're still tuning accuracy on Day 8, you are actively losing rubric points elsewhere.
2. **Day 14 is a real buffer, not a task day.** If Days 1–13 go perfectly, use Day 14 to harden tests and polish reports instead of starting new work.

---

## 3. Technical Architecture & Stack

| Layer | Tool / Framework | Purpose |
|---|---|---|
| **Data versioning** | DVC + Git | Version images, manifest, corrupted test sets; `dvc repro` reproducibility |
| **Data validation** | pytest + custom asserts | Manifest integrity, label map, split leakage, min-images-per-class |
| **Experiment tracking** | MLflow | Runs, params (backbone, lr, batch_size, temperature), metrics (top-1, F1-macro, ECE, coverage, selective accuracy) |
| **Model registry** | MLflow Model Registry | `PetBreedClassifier` staged → Production |
| **Training** | PyTorch + torchvision | ResNet-50 / ResNet-18 / MobileNetV3-Small transfer learning |
| **Calibration** | Temperature scaling (custom or `torch.nn` module) | Reliability diagrams, calibrated abstention |
| **Serving (Python)** | FastAPI + Pydantic | `/predict`, `/health`, input validation |
| **Serving (production)** | BentoML (batchable Runner) | Model packaging, batching |
| **GPU inference** | TensorRT FP16 + NVIDIA Triton | Dynamic batching, GPU-optimized serving |
| **CPU inference** | ONNX Runtime + OpenVINO | Mandatory CPU path, cross-checked against PyTorch |
| **Optimization** | Structured pruning, INT8 PTQ, QAT, Knowledge Distillation | Five-technique benchmark matrix |
| **Load testing** | Locust | p95 latency, before/after each optimization stage |
| **Containerization** | Docker + docker-compose | Reproducible deploy, port 8000, `/health` healthcheck |
| **CI/CD** | GitHub Actions | lint → test → docker build → push, quality gate on top-1 |
| **Drift detection** | MMD / domain classifier (embeddings) + pixel-statistics detector | Ground-truth-scored against your corruption suite |
| **Monitoring** | Prometheus + Grafana | Drift scores, p95, confidence distribution panels |
| **Data drift reporting** | Evidently | Per-batch reports |
| **Orchestration** | Airflow | Drift-triggered retraining DAG |
| **Rollout** | nginx canary config | 5/95 weighted traffic split |

---

## 4. Step-by-Step Implementation Guide

### Phase A — Data Foundation (Days 1–3)
1. `pip install -e .` from a clean `src/` layout with `pyproject.toml`.
2. Download Oxford-IIIT Pet via torchvision; use the shipped trainval/test split as-is.
3. Carve a validation fold from trainval with a **fixed seed**; commit the index files. Never open `test` until optimization/reporting (Session 4 equivalent — your Day 11+).
4. Build `data/manifest.py` producing one JSON record per image per the schema (image_id, path, breed, species, class_index, split, corruption, severity, width, height).
5. Sort the label map deterministically and commit it — never rely on directory-listing order.
6. Write `data/corruptions.py`: Gaussian blur, brightness ± , JPEG q30, downscale/upscale to 96×96, motion blur — each at 3 severities. Generate corrupted test-set copies.
7. Wire both as `dvc.yaml` stages; `dvc repro` must rebuild everything from the source archive.
8. Write validation tests: every path exists/opens, no image_id crosses splits, label map = 37 entries matching reference, every class ≥50 training images, no image <32×32.

### Phase B — Modeling & Calibration (Days 4–6)
9. Train baseline ResNet-50 with a transfer-learning head; export the **exact eval transform** (ImageNet mean/std, resize, center-crop) alongside the weights — load from one shared location.
10. Log ≥5 MLflow runs across ResNet-50, ResNet-18, MobileNetV3-Small (top-1, macro-F1, ECE, coverage, selective accuracy). Screenshot the comparison view.
11. **Freeze the architecture choice.** Do not revisit training after this point except for the retraining-loop demo later.
12. Fit temperature scaling on the validation fold; plot reliability diagrams before/after; set the abstention threshold from the *calibrated* score, not raw softmax. Log temperature as an MLflow param.
13. Register the best model as `PetBreedClassifier`, promote to Production stage.

### Phase C — Serving (Days 7–9)
14. Build FastAPI `/predict` (multipart image → breed, species, confidence, top_3, decision, model_version) and `/health` (status, model_version, num_classes).
15. Add Pydantic + file validation: non-image → 422, oversized → 422, 4-channel PNG → 200 via `.convert("RGB")` — never 500. Test with curl.
16. **Write the parity test first, not last:** same image through training path and API path must agree to 1e-4 in logits. This is the #1 silent-failure point in the whole project — do not skip it.
17. Wrap in BentoML with `batchable=True` Runner; confirm `bentoml models list` and `bentoml serve` work locally.
18. Dockerize; `docker compose up` starts the service on port 8000 with a working `/health` healthcheck. Write the exact 3-command README section.
19. Set up GitHub Actions: lint → test → docker build → push on main, with a CI gate that fails if top-1 drops below baseline.

### Phase D — Optimization Matrix (Days 10–12)
20. Locust baseline report on the unoptimized FastAPI service.
21. Export ONNX; test PyTorch vs ONNX logit agreement (1e-4) on 200 images. Stand up ONNX Runtime and OpenVINO CPU paths; record p95 for both — **label the hardware**, never compare a Colab T4 number against a laptop CPU number in the same column.
22. Build TensorRT FP16 engine, serve via Triton with dynamic batching (GPU). Locust report after TensorRT.
23. Apply structured pruning (document sparsity + accuracy delta), INT8 PTQ with a calibration set (`model_int8.onnx`), QAT (compare vs PTQ), and distill ResNet-50 → MobileNetV3-Small (commit student weights).
24. Assemble the single benchmark table: baseline vs pruned vs PTQ vs QAT vs distilled vs TensorRT FP16 — columns: top-1, p95, size, hardware. **Every row that got worse gets one honest sentence explaining why.**

### Phase E — Monitoring & Retraining Loop (Days 13–14)
25. Batch-score ≥1,000 images to `/data/scoring/output/`.
26. Implement embedding drift (MMD or domain classifier on penultimate-layer features) and a cheap pixel-statistics detector (brightness/contrast/sharpness); log both per batch, separately from confidence-distribution drift.
27. Score both detectors against your own corruption ground truth: build the **detector scorecard** — which detector caught which corruption, at which severity, with false-alarm rate on clean batches.
28. Generate an Evidently report on the latest batch; expose drift scores and p95 at `/metrics` via Prometheus; build a 3-panel Grafana dashboard (p95, drift score, confidence distribution).
29. Wire a drift-above-threshold alert to trigger an Airflow retraining DAG: fine-tune on the corrupted distribution → quality gate (promote only if top-1 ≥ Production − 0.01) → promote or reject. **Actually trigger and screenshot one run.**
30. Configure nginx canary (5/95 weight); document rollout stages in README.

### Phase F — Report & Submission (Day 15)
31. Final architecture diagram covering all 5 conceptual sessions (data → model → serving → optimization → monitoring/retraining).
32. Write the honesty-clause section: for each of the five optimization techniques, one sentence of what it cost/gained and why — fabricated numbers are an outright failure condition, so if a technique underperformed, say so.
33. Run the full checklist below top to bottom. Confirm `dvc status` is clean and `dvc repro` reproduces training within ±0.005 top-1.
34. Submit.

---

## 5. Deliverables & Final Checklist

### Code, Packaging, Tracking, Versioning
- [x] `src/` layout with `pyproject.toml`; `pip install -e .` works
- [x] Manifest + corruption suite generated by committed scripts; documented in `data/README.md`
- [x] Label map committed, sorted, 37 entries, test asserts match to reference
- [x] Model loaded in a typed class; weights + eval transform loaded once at startup
- [x] Parity test: training-path vs API-path logits agree to 1e-4
- [x] `/predict` returns `{breed, species, confidence, top_3, decision, model_version}`
- [x] Validation rejects non-image / oversized / 4-channel PNG correctly (422 or 200, never 500) — curl-tested
- [x] Temperature scaling fitted; reliability diagrams in `/reports/calibration.png`
- [x] Abstention threshold set from calibrated scores; coverage + selective accuracy in README
- [x] `/health` returns `{status, model_version, num_classes}`; wired to Docker healthcheck
- [x] `docker build` + `docker compose up` work; service on port 8000
- [x] README has exactly 3 run commands
- [x] MLflow tracking server running, UI accessible
- [x] ≥5 runs across ≥3 backbones logged (backbone, lr, batch_size, top1, f1_macro, ece, temperature)
- [x] MLflow comparison screenshot in `/reports/mlflow_comparison.png`
- [x] Best model registered and promoted to Production
- [ ] Images, manifest, corrupted sets DVC-tracked; `dvc status` clean
- [ ] `dvc repro` reproduces training within ±0.005 top-1
- [x] GitHub Actions: lint → test → docker build → push on main
- [x] CI fails on top-1 regression below baseline — documented in README

### Serving, Monitoring, Optimization
- [x] BentoML batchable Runner; `bentoml models list` + `bentoml serve` work
- [x] Locust report before optimization (`/reports/locust_fastapi.html`)
- [x] ONNX export; parity test (1e-4) on 200 images
- [x] ONNX Runtime + OpenVINO CPU paths live; p95 for both in README
- [ ] TensorRT FP16 engine on Triton with dynamic batching; hardware documented
- [ ] Locust report after TensorRT (`/reports/locust_trt.html`)
- [ ] Batch scoring ≥1,000 images → `/data/scoring/output/`
- [ ] nginx canary config (5/95); rollout stages in README
- [ ] Embedding drift detector (MMD/domain classifier), logged per batch
- [ ] Pixel-statistics detector, logged per batch
- [ ] Confidence-distribution drift tracked separately from input drift
- [ ] Detector scorecard vs corruption ground truth (with false-alarm rates)
- [ ] Evidently report saved in `/reports/`
- [ ] Drift check triggered after every batch scoring run
- [ ] Prometheus exposes drift scores + p95 at `/metrics`
- [ ] Grafana: ≥3 panels, screenshot in README
- [ ] Drift-threshold alert → Airflow retraining DAG triggered run shown in README
- [ ] Retraining quality gate enforced (promote only if top-1 ≥ Production − 0.01)
- [x] Structured pruning applied; sparsity + accuracy delta documented
- [ ] INT8 PTQ with calibration set; `model_int8.onnx` committed (generated & evaluated locally/Colab; `/models/*` binaries are `.gitignore`d, not committed to Git)
- [ ] QAT run; accuracy compared against PTQ
- [ ] ResNet-50 → MobileNetV3-Small distillation; student weights committed
- [ ] Final benchmark table: baseline / pruned / PTQ / QAT / distilled / TensorRT FP16 (top-1, p95, size, hardware)
- [ ] Every regressed row explained in one honest sentence
- [ ] Final architecture diagram covering all 5 sessions in README

### Submission-Day Sanity Checks
- [ ] No fabricated numbers anywhere — negative results are reported, not hidden
- [ ] Confusion matrix included; confusable-breed pairs explained via abstention, not more training
- [ ] Hardware labeled on every latency number (no GPU-vs-CPU column mixing)
- [ ] All screenshots present in `/reports/`
- [ ] Repo pushed, CI green, final tag/commit noted for submission
