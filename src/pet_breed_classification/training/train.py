"""
Baseline training: ResNet-50, ResNet-18, or MobileNetV3-Small on the Pet
Breed manifest, logged to MLflow.

Loads train/val records from the manifest (never test), fine-tunes an
ImageNet-pretrained backbone (selected via --backbone), and tracks the
best validation checkpoint. Preprocessing reuses features.py's shared
constants/loader so training and future serving never drift apart.

Run:
    uv run train                                  # defaults: resnet50, config.py's LR/epochs
    uv run train --backbone resnet18
    uv run train --backbone mobilenet_v3_small
    uv run train --backbone resnet50 --lr 0.00003
    uv run train --backbone mobilenet_v3_small --epochs 20
    # or directly:
    uv run python -m pet_breed_classification.train --backbone resnet18
"""

import argparse

import mlflow
import torch
from torch import nn

from pet_breed_classification import config
from pet_breed_classification.data.dataset import build_dataloaders
from pet_breed_classification.models.architecture import build_model, get_device
from pet_breed_classification.models.checkpoint import save_checkpoint
from pet_breed_classification.training.engine import train_one_epoch, validate

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backbone",
        choices=config.SUPPORTED_BACKBONES,
        default="resnet50",
        help="Which backbone to train (default: resnet50).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=config.LEARNING_RATE,
        help=f"Learning rate (default: {config.LEARNING_RATE}, from config.py).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.NUM_EPOCHS,
        help=f"Number of epochs (default: {config.NUM_EPOCHS}, from config.py).",
    )
    args = parser.parse_args()
    backbone_name = args.backbone
    learning_rate = args.lr
    num_epochs = args.epochs

    device = get_device()
    print(f"Using device: {device}")
    print(f"Backbone: {backbone_name} | lr={learning_rate} | epochs={num_epochs}")

    train_loader, val_loader = build_dataloaders()
    model = build_model(backbone_name).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_val_top1 = 0.0

    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run():
        mlflow.set_tags(
            {
                "model_version": config.MODEL_VERSION,
                "dataset": config.DATASET_NAME,
            }
        )

        mlflow.log_params(
            {
                "backbone": backbone_name,
                "learning_rate": learning_rate,
                "batch_size": config.BATCH_SIZE,
                "num_epochs": num_epochs,
                "split_seed": config.SPLIT_SEED,
                "num_classes": config.NUM_CLASSES,
            }
        )

        for epoch in range(1, num_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_metrics = validate(model, val_loader, criterion, device)

            print(
                f"epoch {epoch}/{num_epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['val_loss']:.4f} | "
                f"val_top1={val_metrics['val_top1']:.4f} | "
                f"val_macro_f1={val_metrics['val_macro_f1']:.4f} | "
                f"val_ece={val_metrics['val_ece']:.4f}"
            )

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            for name, value in val_metrics.items():
                mlflow.log_metric(name, value, step=epoch)

            if val_metrics["val_top1"] > best_val_top1:
                best_val_top1 = val_metrics["val_top1"]

                weights_path, transform_path = save_checkpoint(model, backbone_name)
                mlflow.log_artifact(weights_path)
                mlflow.log_artifact(transform_path)

        mlflow.log_metric("best_val_top1", best_val_top1)

        print(f"Done. Best val_top1={best_val_top1:.4f}")


if __name__ == "__main__":
    main()