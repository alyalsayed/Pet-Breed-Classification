# Google Colab T4 Guide — Day 11 Pruning Fine-Tuning & INT8 PTQ Evaluation

Use this guide to run the resource-intensive **physical structured pruning (with 3-epoch T4 fine-tuning)** and **symmetric INT8 PTQ (`MinMax` / `Percentile` / `Entropy` on `val` → `test`)** on a **Google Colab T4 GPU**, keeping your local CPU idle.

---

## 1. Verify Colab T4 GPU & Dependencies

```bash
!nvidia-smi
!python -c "import torch; assert torch.cuda.is_available(), 'No CUDA GPU!'; print('CUDA:', torch.cuda.get_device_name(0))"
!pip install -q onnx onnxruntime
```

---

## 2. Clone Repo, Upload Baseline Weights & Ensure Dataset

```bash
%cd /content
!git clone https://github.com/alyalsayed/Pet-Breed-Classification.git /content/Pet-Breed-Classification-opt
%cd /content/Pet-Breed-Classification-opt
!pip install -q -e .

# Upload or copy from Google Drive into ./models/:
#   - models/resnet50_best.pt
#   - models/resnet50_best.onnx
!ls -lh models/resnet50_best.pt models/resnet50_best.onnx

# Download Oxford-IIIT Pet into data/raw/ only if not already present in Colab
!python -c "from pathlib import Path; from torchvision.datasets import OxfordIIITPet; p = Path('data/raw/oxford-iiit-pet/images'); p.exists() or OxfordIIITPet(root='data/raw', download=True)"
```

---

## 3. Run Physical Structured Pruning (3-Epoch T4 Fine-Tuning) & INT8 PTQ

```bash
!python -m pet_breed_classification.optimization.pruning_ptq \
  --sparsity 0.25 \
  --bn-recalib-images 256 \
  --finetune-epochs 3 \
  --calib-images 128 \
  --eval-split test \
  --num-runs 60 \
  --output-json reports/cpu_optimization.json
```

This generates:
- `models/resnet50_pruned_struct.pt` (physically pruned ResNet-50, smaller param count & file size)
- `models/model_int8_improved.onnx` (best symmetric `QInt8` PTQ configuration selected on `val`, evaluated once on `test`)
- `reports/cpu_optimization.json` (preserving `reports/day11_cpu_optimization.json` untouched)

---

## 4. Save Artifacts to Google Drive & Download Back Locally

```python
from google.colab import drive
import shutil
from pathlib import Path

drive.mount('/content/drive')
dst = Path('/content/drive/MyDrive/pet_breed_day11_opt')
dst.mkdir(parents=True, exist_ok=True)
for src in [
    'reports/cpu_optimization.json',
    'models/resnet50_pruned_struct.pt',
    'models/model_int8_improved.onnx',
]:
    shutil.copy2(src, dst / Path(src).name)
print('Saved artifacts to:', dst)
```

Download `reports/cpu_optimization.json` into your local `reports/` directory.
