# Google Colab T4 GPU Execution Guide (TensorRT FP16 + Triton)

Because the local development machine is CPU-only (`Intel Core i5-4590`), **TensorRT FP16 + NVIDIA Triton Inference Server** experiments must be run on a **Google Colab T4 GPU**. Structured pruning and INT8 PTQ can run locally on CPU (implemented in `src/pet_breed_classification/optimization/pruning_ptq.py`), or optionally on Colab.

---

## 1. Colab Runtime & Dependencies Setup

1. Open [Google Colab](https://colab.research.google.com/), create a new notebook, and select **Runtime → Change runtime type → T4 GPU**.
2. Verify GPU allocation and Python version:
   ```bash
   !nvidia-smi
   !python --version
   ```
3. Install TensorRT Python bindings and benchmarking dependencies:
   ```bash
   !pip install -q tensorrt locust httpx numpy pillow onnx
   ```
   > **Note:** `scripts/colab_trt_triton.py` uses the **TensorRT Python API** (`tensorrt.Builder`, `create_network`, `OnnxParser`, `OptimizationProfile`, `build_serialized_network`) and does **not** require `trtexec`. If `tritonserver` is not installed in Colab, the script will still build and save the TensorRT `.plan` engine and cleanly skip the Triton/Locust step.

---

## 2. Transfer Project Files & Model Weights to Colab

1. Clone the repository and install the package:
   ```bash
   !git clone https://github.com/alyalsayed/Pet-Breed-Classification.git
   %cd Pet-Breed-Classification
   !pip install -e .
   ```
2. Upload `models/resnet50_best.onnx` (exported in Day 10) into `models/` via the Colab file browser or Google Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   # Copy your resnet50_best.onnx into ./models/resnet50_best.onnx
   ```

---

## 3. Build TensorRT FP16 Engine (Python API) & Optional Triton + Locust

The Triton model repository is pre-configured at `serving/triton/model_repository/pet_breed_trt/config.pbtxt` with:
- `platform: "tensorrt_plan"`
- `max_batch_size: 16`
- `dynamic_batching { preferred_batch_size: [ 4, 8, 16 ], max_queue_delay_microseconds: 5000 }`
- `instance_group [ { count: 1, kind: KIND_GPU } ]`

Run the script on Colab T4:
```bash
!python scripts/colab_trt_triton.py \
  --onnx-path models/resnet50_best.onnx \
  --model-repo serving/triton/model_repository \
  --locust-html reports/locust_trt.html \
  --bench-json reports/trt_benchmark.json
```

This script:
1. Verifies an NVIDIA GPU is active via `nvidia-smi`.
2. Parses `models/resnet50_best.onnx` using `trt.OnnxParser`.
3. Enables `trt.BuilderFlag.FP16` when `builder.platform_has_fast_fp16` is `True`.
4. Configures dynamic batching on input `"input"` (`min=(1,3,224,224)`, `opt=(8,3,224,224)`, `max=(16,3,224,224)`).
5. Saves the serialized engine to `serving/triton/model_repository/pet_breed_trt/1/model.plan`.
6. Launches `tritonserver` + `tests/locustfile_triton.py` if `tritonserver` is in `PATH`, or skips Triton cleanly and records `reports/trt_benchmark.json`.

---

## 4. Save & Download Results Back to the Local Project

Download the generated artifacts from Colab into your local repository:
1. `reports/trt_benchmark.json` → `reports/trt_benchmark.json`
2. `reports/locust_trt.html` → `reports/locust_trt.html` (when Triton ran)
3. `reports/locust_trt_stats.csv` → `reports/locust_trt_stats.csv` (when Triton ran)

Once downloaded, update the benchmark table in `README.md` with the observed T4 GPU results and check off the TensorRT/Triton boxes in `plan.md`.
