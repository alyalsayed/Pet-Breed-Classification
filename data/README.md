# Data Foundation — Oxford-IIIT Pet Dataset & Corruption Suite

This directory holds the raw dataset, deterministic splits, JSON manifests, sorted label map, and synthetic corruption suite, all tracked and reproducible via DVC (`dvc.yaml`).

## Directory Layout

- `raw/oxford-iiit-pet/` — Raw Oxford-IIIT Pet images and annotations downloaded via `torchvision.datasets.OxfordIIITPet`.
- `processed/splits/` — Fixed `train.txt`, `val.txt` (15% carved from `trainval` with `SPLIT_SEED = 42`), and `test.txt` index files.
- `processed/label_map.json` — Deterministically sorted mapping of all 37 pet breeds (`0`–`36`).
- `processed/manifest.json` — Per-image metadata schema (`image_id`, `path`, `breed`, `species`, `class_index`, `split`, `corruption`, `severity`, `width`, `height`).
- `processed/corrupted/` — Corrupted copies of the test split across 6 corruption types (`blur`, `brightness_up`, `brightness_down`, `jpeg_compression`, `downscale_upscale`, `motion_blur`) × 3 severity levels (`1`, `2`, `3`).
- `processed/corrupted_manifest.json` — Manifest tracking all corrupted test images with ground-truth corruption type and severity labels.

## Reproducibility Pipeline (`dvc.yaml`)

1. `make_splits` (`uv run data`): Downloads dataset and generates deterministic `train.txt`, `val.txt`, and `test.txt` splits.
2. `build_manifest` (`uv run manifest`): Builds `manifest.json` and sorted `label_map.json`.
3. `build_corruptions` (`uv run corruptions`): Generates the 3-severity corruption suite and `corrupted_manifest.json`.
