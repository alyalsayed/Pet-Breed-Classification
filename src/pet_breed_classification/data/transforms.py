"""
Shared preprocessing for the Pet Breed Classification project.

This is the single place the eval/inference transform is defined. Training
(train.py), validation, and — later — the serving API must all import
get_eval_transform() and load_image() from here rather than redefining
their own preprocessing. This is what prevents train/serve preprocessing
skew, the most common silent failure mode for this kind of project.

Augmentation (random crop/flip, etc.) is intentionally NOT here — it is
training-only and belongs in train.py, applied on top of this transform,
never mixed into it.
"""

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pet_breed_classification import config


def preprocess_image_numpy(img: Image.Image) -> np.ndarray:
    """Pure PIL + NumPy preprocessing matching ``get_eval_transform()``."""
    w, h = img.size
    short, long = (w, h) if w <= h else (h, w)
    new_short = config.RESIZE_SIZE
    new_long = int(new_short * long / short)
    new_w, new_h = (new_short, new_long) if w <= h else (new_long, new_short)
    if (w, h) != (new_w, new_h):
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    cw, ch = img.size
    left = int(round((cw - config.IMAGE_SIZE) / 2.0))
    top = int(round((ch - config.IMAGE_SIZE) / 2.0))
    img = img.crop((left, top, left + config.IMAGE_SIZE, top + config.IMAGE_SIZE))

    arr = np.asarray(img, dtype=np.float32) / np.float32(255.0)
    mean = np.array(config.IMAGENET_MEAN, dtype=np.float32)
    std = np.array(config.IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def get_eval_transform() -> Any:
    """The single, deterministic preprocessing transform for the model.

    Used for training-time evaluation, validation, testing, and — once
    exported alongside the trained weights — for serving. No randomness.
    """
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(config.RESIZE_SIZE),
            transforms.CenterCrop(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )


def load_image(source: Path | str | bytes | io.BytesIO) -> Image.Image:
    """Load an image and force RGB.

    Accepts a filesystem Path, string path, raw bytes, or BytesIO buffer.
    Converting to RGB here, in the one shared loading path, keeps training
    and serving consistent regardless of the source image's original mode
    (CMYK, grayscale, RGBA, etc.).
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    with Image.open(source) as img:
        return img.convert("RGB")


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Explicit helper to load an image from in-memory bytes and force RGB."""
    return load_image(data)