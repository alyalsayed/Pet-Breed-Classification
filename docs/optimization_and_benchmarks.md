# Optimization & Benchmarking Guide

This guide summarizes the implemented inference backends, model compression experiments, and verified hardware-labeled benchmarks across local CPU (`Intel Core i5-4590`, 4C) and Google Colab (`2 vCPU` / `NVIDIA Tesla T4`).

---

## 1. CPU Inference Backends (`src/pet_breed_classification/inference/cpu_backends.py`)

* **ONNX Export & Parity (`tests/test_onnx_parity.py`):**
  * Exported `models/resnet50_best.onnx` (`89.89 MB`, opset 17, dynamic batch axis).
  * Verified PyTorch vs ONNX Runtime logit agreement across **200 `val` images**: `max_abs_diff = 9.06e-06` (`≤ 1e-4`), `mean_abs_diff = 8.91e-07`.
* **Local CPU Latency (`Intel i5-4590`, `batch_size=1`, 10 warmup + 60 runs, `reports/cpu_benchmark_day10.json`):**
  * PyTorch FP32: `p50 = 92.59 ms`, `p95 = 99.42 ms`, `10.85 img/s`
  * ONNX Runtime FP32: `p50 = 33.68 ms`, `p95 = 36.18 ms`, `30.98 img/s`
  * OpenVINO FP32: `p50 = 38.56 ms`, `p95 = 44.71 ms`, `26.17 img/s`

---

## 2. Physical Structured Pruning (`src/pet_breed_classification/optimization/pruning_ptq.py`)

* **Initial Failed Run (`reports/day11_cpu_optimization.json`):** One-shot 30% `ln_structured` zeroing across all `Conv2d` layers without removing tensors (`90.27 MB`) or recalibrating `BatchNorm2d` collapsed `test` Top-1 from `0.9062` to `0.0237`.
* **Fixed Physical Pruning (`reports/cpu_optimization.json`):**
  * `physically_prune_resnet50_bottlenecks` physically slices internal `Bottleneck` channels (`conv1 → bn1 → conv2 → bn2 → conv3`), preserving `conv1` stem, `downsample`, `bn3`, and `fc`.
  * Followed by `train`-only `BatchNorm2d` recalibration (`256` images) and 3-epoch Colab T4 fine-tuning.
  * **Result (`test`, 3,669 images):** `23,583,845 → 16,288,933` params (`-30.93%`), `90.27 MB → 62.45 MB`, **`0.8942` Top-1** (`-0.0120` delta).

---

## 3. Symmetric INT8 Static PTQ (`src/pet_breed_classification/optimization/pruning_ptq.py`)

* **Initial Failed Run (`reports/day11_cpu_optimization.json`):** Asymmetric `QUInt8` + `MinMax` on all ops dropped `test` Top-1 to `0.3565` (`22.98 MB`).
* **Fixed Symmetric PTQ (`reports/cpu_optimization.json`):**
  * Compared 4 `QInt8` + per-channel `QInt8` variants on `val` (`551` images, `64` calibration images):
    * `qint8_minmax_all`: `val_top1 = 0.7114`
    * `qint8_minmax_excl` (excluding `/conv1/Conv`, `/fc/Gemm`): `val_top1 = 0.8221`
    * `qint8_entropy_excl`: `val_top1 = 0.8221`
    * **`qint8_percentile_excl`** *(selected)*: **`val_top1 = 0.9365`** (`mean_abs_diff = 0.1225`, `cos_sim = 0.9990`)
  * **Single `test` Evaluation (3,669 images):** **`0.9041` Top-1** (`-0.0021` delta vs `0.9062`), **`23.22 MB`** (`3.87×` smaller).

---

## 4. TensorRT 11.5 FP16 on NVIDIA Tesla T4 (`scripts/colab_trt_triton.py`)

* Built via TensorRT 11 Python API (`OnnxParser` + strongly typed FP16 ONNX, dynamic batch `min=1, opt=8, max=16`, `45.27 MB`, `reports/trt_benchmark.json`).
* **Direct CUDA `execute_async_v3` Results (`test`, 3,669 images):**
  * `batch=1`: `p50 = 2.039 ms`, `p95 = 3.888 ms`, `408.19 img/s`, **`0.9060` Top-1** (`-0.0002` delta)
  * `batch=8`: `p50 = 4.396 ms`, `p95 = 4.508 ms`, `1,822.96 img/s`, **`0.9060` Top-1**
* **Pending:** Live NVIDIA Triton serving + `reports/locust_trt.html` (blocked in Colab due to missing `tritonserver`/nested Docker).

---

## 5. Day 12: QAT, Knowledge Distillation & Unified Benchmark (Code Ready, Colab Run Pending)

* **ResNet-50 QAT (`src/pet_breed_classification/optimization/qat.py`, `uv run optimize-qat`):**
  * Uses FX graph mode (`prepare_qat_fx`) with non-fused `FakeQuantize` (`MovingAverageMinMaxObserver` for activations, `MovingAveragePerChannelMinMaxObserver` for weights) trained on GPU, then disables observers and exports the fake-quantized graph directly to ONNX opset 17 with `QuantizeLinear`/`DequantizeLinear` (QDQ) nodes (`convert_fx()` is optional via `--convert-pt` and disabled by default).
  * Verified to run on `ORT CPUExecutionProvider` and compared against the Day 11 INT8 PTQ baseline (`0.9041` Top-1, `23.22 MB`).
* **Knowledge Distillation (`src/pet_breed_classification/optimization/distillation.py`, `uv run optimize-distill`):**
  * Frozen `resnet50` teacher → `mobilenet_v3_small` student trained for **20 epochs** (matching the standalone `mobilenet_v3_small` 20-epoch baseline of `0.8621` val Top-1), reporting both `val` and `test` Top-1.
  * Loss uses `KL(teacher || student)` with `T = 4.0`, `alpha = 0.3`:
    $$\mathcal{L} = \alpha \cdot \text{CE}(z_s, y) + (1 - \alpha) \cdot T^2 \cdot \text{KL}\!\left(\sigma(z_t / T) \,\|\, \sigma(z_s / T)\right)$$
    implemented as `F.kl_div(F.log_softmax(z_s / T, dim=1), F.softmax(z_t / T, dim=1), reduction="batchmean") * T**2`.
* **Unified Benchmark Aggregator (`src/pet_breed_classification/optimization/benchmark_summary.py`, `uv run day12-benchmark`):**
  * Combines Day 10, Day 11, Day 12 QAT/KD, and TensorRT 11.5 results into `reports/day12_benchmark.json` while keeping hardware labels strictly separated.
