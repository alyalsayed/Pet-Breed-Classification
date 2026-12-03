# Pet Breed Classification — Final Submission Report

## 1. End-to-End System Overview (5 Conceptual Sessions)
1. **Data Foundation (Phase A):** Deterministic `train` / `val` (`551`) / `test` (`3,669`) splits (`SPLIT_SEED = 42`), sorted 37-class `label_map.json`, JSON manifests, and a 6-type × 3-severity synthetic corruption suite (`66,042` images) orchestrated via DVC.
2. **Modeling, Calibration & Registry (Phase B):** 5 MLflow runs across 3 backbones (`resnet50`, `resnet18`, `mobilenet_v3_small`), temperature scaling (`T = 0.7726`, ECE `0.0547 -> 0.0369`), abstention threshold (`0.3481`, `99.27%` coverage, `95.06%` selective accuracy), and `PetBreedClassifier@production` (`v1`).
3. **Serving & CI/CD (Phase C):** FastAPI (`/health`, `/predict`, `/metrics`) with PyTorch primary + ONNX Runtime CPU fallback, BentoML adaptive batching, multi-stage Docker Compose, and GitHub Actions CI/CD (`ruff`, `pytest --cov`, SHA-256 ONNX verification, ONNX `quality-gate`, Docker smoke test, and Docker Hub push).
4. **Optimization Matrix (Phase D):** ONNX Runtime & OpenVINO CPU, physical bottleneck pruning (`-30.93%` params), symmetric `QInt8` + `Percentile` PTQ, FX QAT (QDQ ONNX), ResNet-50 → MobileNetV3-Small knowledge distillation, and TensorRT 11.5 FP16 on NVIDIA Tesla T4.
5. **Monitoring, Drift & Canary (Phase E):** Batch scoring, MMD²/domain-AUC/KS drift detectors validated across `50` disjoint `test` batches and `18 × 3,669` corruption slices, Evidently HTML report, Prometheus `/metrics`, 3-panel Grafana dashboard, two-tier Airflow DAG, and Nginx 95/5 canary.

---

## 2. Honesty-Clause Optimization Summary

| Variant | Hardware | Test Top-1 | Size (MB) | p95 (ms) | Honest Cost / Gain Explanation |
|---|---|---|---|---|---|
| PyTorch FP32 (Baseline) | Intel i5-4590 (4C) | 0.9062 | 90.27 | 99.42 | Reference baseline (`10.85 img/s`). |
| ONNX Runtime FP32 | Intel i5-4590 (4C) | 0.9062 | 89.89 | 36.18 | **2.75×** lower p95 latency (`9.06e-06` parity) via graph fusion. |
| OpenVINO FP32 | Intel i5-4590 (4C) | 0.9062 | 89.89 | 44.71 | **2.22×** lower p95 latency on CPU. |
| Uncalibrated Pruning *(initial)* | Intel i5-4590 (4C) | 0.0237 | 90.27 | 83.64 | **Regressed (-88.25 pp):** zeroing weights without removing channels or recalibrating BN collapsed activations. |
| Physical Pruning (25% + FT) | Colab 2 vCPU | 0.8942 | 62.45 | 119.33 | **-30.93% params / -30.8% size**, costing **-1.20 pp** Top-1 after BN recalibration + 3ep T4 FT. |
| `QUInt8` + `MinMax` PTQ *(initial)* | Intel i5-4590 (4C) | 0.3565 | 22.98 | 25.68 | **Regressed (-54.97 pp):** asymmetric `QUInt8` across residual `Add` and stem/head clipped logits. |
| Symmetric `QInt8` + `Percentile` PTQ | Colab 2 vCPU | 0.9041 | 23.22 | 125.06 | **3.87× smaller**, only **-0.21 pp** Top-1 by excluding `/conv1/Conv` & `/fc/Gemm`. |
| **INT8 QAT (FX QDQ ONNX)** | Intel i5-4590 (4C) | **0.9226** | 90.60 | 168.49 | **+1.64 pp** over FP32 (+1.85 pp vs PTQ), but unpacked QDQ weights keep size at `90.60 MB` and slow non-VNNI CPU. |
| **Distilled MobileNetV3-Small** | Intel i5-4590 (4C) | 0.8493 | **5.94** | **4.69** | **15.1× smaller, 533.42 img/s** (`+3.63 pp` val over standalone student), costing **-5.69 pp** test Top-1 vs ResNet-50. |
| **TensorRT 11.5 FP16 (`batch=8`)** | Tesla T4 (GPU) | 0.9060 | 45.27 | 4.508 | **1,822.96 img/s** (`2×` smaller than FP32) with `-0.02 pp` Top-1 delta. |

---

## 3. Monitoring, Drift & Canary Verification
* **50-Fold Drift Scorecard (`reports/detector_scorecard.json`):** `0/50` clean false alarms (Wilson 95% CI `[0.0000, 0.0713]`), `18/18` input drift detection, and `10/14` harmful shifts (`<= -2.0 pp`) caught by `retraining_recommended` with `0/4` false positives (`4/14` missed: `brightness_up_s2/s3`, `gaussian_blur_s1`, `motion_blur_s1` — all `50/50` caught by `input_drift_detected`).
* **Live Canary & Monitoring (`reports/day14_live_verification.json`):** `100/100` `200 OK` requests through Nginx (`95` stable / `5` canary), Prometheus scraping both `api:8000` and `api-canary:8000`, and all 3 Grafana panels receiving live data. Real 100-image `test` abstention rate is `0.03` (`1.0` in the smoke test came from solid-color synthetic JPEGs). `reports/latest_drift.json` holds a demo `downscale_upscale_s2` snapshot (`mmd2 = 0.085322`, `pixel_max_ks = 0.9985`, `confidence_ks = 0.4662`) to verify drift gauge responsiveness alongside the clean baseline (`reports/drift_clean_test.json`).

---

## 4. Limitations
1. **NVIDIA Triton (`tritonserver`):** Triton config and `tests/locustfile_triton.py` are ready, but `tritonserver` is unavailable in Google Colab (no nested Docker), so live Triton serving and `reports/locust_trt.html` remain pending on a dedicated GPU host.
2. **Threshold Scope:** Frozen drift thresholds (`0.00989` MMD², `0.5913` AUC, `0.2801` pixel KS, `0.2968` confidence KS) are calibrated and valid **only for `batch_size = 60` against `ref_size = 669`**; `val` calibration (`551` images) uses correlated permutation pairs.
3. **Canary Routing Validation:** `api-canary` in `docker-compose.yml` currently serves the same `PetBreedClassifier@production` (`v1`) model for 95/5 routing verification until a candidate model alias/checkpoint is promoted.
4. **QAT ONNX Disk Size:** FX QDQ ONNX preserves FP32 weights alongside `QuantizeLinear`/`DequantizeLinear` nodes (`90.60 MB`) rather than packing INT8 constants on disk.
5. **DVC Lock Paths (`dvc.lock`):** `dvc.lock` still records pre-refactor module paths (`src/pet_breed_classification/data.py`, etc.) because `dvc` is not installed in WSL and Windows `dvc commit --force` timed out hashing ~91k files. Refreshing `dvc.lock` requires running `dvc commit --force` in a Linux/WSL environment with `dvc` installed.
