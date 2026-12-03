"""
Data package for Pet Breed Classification.

Submodules:
- download: Dataset download and extraction
- manifest: Manifest generation, label map creation, and split record loading
- corruptions: Synthetic corruption generation suite
- dataset: PyTorch Dataset & DataLoader implementations
- transforms: Image preprocessing and evaluation transforms
"""

import importlib.util
import os

from .manifest import (
    build_label_map,
    build_manifest,
    load_index_to_breed,
    load_split_records,
)
from .transforms import (
    get_eval_transform,
    load_image,
    load_image_from_bytes,
    preprocess_image_numpy,
)

_ONNX_ONLY = (
    os.environ.get("PET_BREED_ONNX_ONLY", "").strip().lower() in {"1", "true", "yes"}
    or importlib.util.find_spec("torch") is None
)

if not _ONNX_ONLY:
    from .corruptions import (
        apply_corruption_and_save,
        build_corruptions,
        corrupted_image_output_path,
    )
    from .dataset import (
        PetBreedDataset,
        build_dataloaders,
        build_train_transform,
        build_val_loader,
    )
    from .download import (
        make_splits,
        stratified_split,
        write_index_file,
    )

__all__ = [
    "make_splits",
    "stratified_split",
    "write_index_file",
    "build_label_map",
    "build_manifest",
    "load_index_to_breed",
    "load_split_records",
    "apply_corruption_and_save",
    "build_corruptions",
    "corrupted_image_output_path",
    "PetBreedDataset",
    "build_dataloaders",
    "build_train_transform",
    "build_val_loader",
    "get_eval_transform",
    "load_image",
    "load_image_from_bytes",
]
