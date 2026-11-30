# Google Colab T4 GPU Execution Guide (TensorRT FP16 + Triton)

Because the local development machine is CPU-only (`Intel Core i5-4590`), **TensorRT FP16 + NVIDIA Triton Inference Server** experiments must be run on a **Google Colab T4 GPU**. Structured pruning and INT8 PTQ can run locally on CPU (implemented in `src/pet_breed_classification/optimization/pruning_ptq.py`), or optionally on Colab.

---

## 1. Colab Runtime & Dependencies Setup

1. Open [Google Colab](https://colab.research.google.com/), create a new notebook, and select **Runtime → Change runtime type → T4 GPU**.
2. Verify GPU allocation:
   ```bash
   !nvidia-smi
   ```
3. Install NVIDIA TensorRT, Triton client/dependencies, and Locust:
   ```bash
   !pip install -q locust httpx numpy pillow onnx onnxruntime-gpu
   ```
   > **Note:** On Colab, `trtexec` and `tritonserver` are available via the official NVIDIA Triton Docker container (`nvcr.io/nvidia/tritonserver:24.08-py3`) or via TensorRT apt/pip packages if Docker is unavailable. In Colab (which does not support nested Docker), install TensorRT (`pip install tensorrt`) or use `trtexec` from the TensorRT wheel/tarball, and run Triton via a dedicated GPU VM or NGC container if `tritonserver` is not pre-installed.

---

## 2. Transfer Project Files & Model Weights to Colab

Option A — **Clone from GitHub + upload/sync weights:**
```bash
!git clone <YOUR_REPO_URL> Pet-Breed-Classification
%cd Pet-Breed-Classification
!pip install -e .
```
Upload these artifacts from your local machine into the Colab workspace (via Colab file browser, Google Drive, or `scp`):
- `models/resnet50_best.onnx`
- `models/resnet50_best.pt`
- `data/processed/label_map.json`, `data/processed/manifest.json`, and `data/processed/splits/` (if running evaluation/PTQ on Colab)

Option B — **Mount Google Drive (recommended for large artifacts):**
```python
from google.colab import drive
drive.mount('/content/drive')
# Copy models/resnet50_best.onnx into ./models/
```

---

## 3. Build TensorRT FP16 Engine & Run NVIDIA Triton (Dynamic Batching)

The Triton model repository is pre-configured at `serving/triton/model_repository/pet_breed_trt/config.pbtxt` with:
- `platform: "tensorrt_plan"`
- `max_batch_size: 16`
- `dynamic_batching { preferred_batch_size: [ 4, 8, 16 ], max_queue_delay_microseconds: 5000 }`
- `instance_group [ { count: 1, kind: KIND_GPU } ]`

Run the automated TensorRT + Triton + Locust script (which converts `models/resnet50_best.onnx` → `model.plan` with FP16 + dynamic shapes, starts `tritonserver`, waits for `/v2/health/ready`, runs `tests/locustfile_triton.py`, and records GPU hardware + latency):

```bash
!python scripts/colab_trt_triton.py \
  --onnx-path models/resnet50_best.onnx \
  --model-repo serving/triton/model_repository \
  --locust-html reports/locust_trt.html \
  --bench-json reports/trt_benchmark.json
```

Or run the `trtexec` step manually:
```bash
!trtexec \
  --onnx=models/resnet50_best.onnx \
  --saveEngine=serving/triton/model_repository/pet_breed_trt/1/model.plan \
  --fp16 \
  --minShapes=input:1x3x224x224 \
  --optShapes=input:8x3x224x224 \
  --maxShapes=input:16x3x224x224
```

---

## 4. (Optional) Run INT8 PTQ & Structured Pruning on Colab

These already run locally on CPU, but can also be executed on Colab:
```bash
!python -m pet_breed_classification.optimization.pruning_ptq \
  --sparsity 0.30 \
  --calib-images 128 \
  --eval-split test
```
This generates:
- `models/resnet50_pruned.pt`
- `models/model_int8.onnx`
- `reports/cpu_optimization.json`

---

## 5. Save & Download Results Back to the Local Project

Download the following generated artifacts from Colab and place them in your local repo:
1. `reports/locust_trt.html` → `reports/locust_trt.html`
2. `reports/locust_trt_stats.csv` → `reports/locust_trt_stats.csv`
3. `reports/trt_benchmark.json` → `reports/trt_benchmark.json`
4. `serving/triton/model_repository/pet_breed_trt/1/model.plan` (optional/large; record its size in MB)

Once downloaded, update the benchmark table in `README.md` with the observed T4 GPU `p95`, throughput, and `model.plan` size, and check off the TensorRT/Triton boxes in `plan.md`.
