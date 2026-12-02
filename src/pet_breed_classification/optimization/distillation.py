"""Day 12: ResNet-50 teacher -> MobileNetV3-Small student knowledge distillation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.models.architecture import build_model, get_device
from pet_breed_classification.optimization.pruning_ptq import (
    _evaluate_ort_top1,
    _evaluate_pytorch_top1,
)
from pet_breed_classification.optimization.qat import build_train_loader
from pet_breed_classification.registry.resolver import resolve_model_artifacts


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute alpha * CE(student, targets) + (1 - alpha) * T^2 * KL(teacher || student)."""
    ce_loss = F.cross_entropy(student_logits, targets)
    kd_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature**2)
    total = alpha * ce_loss + (1.0 - alpha) * kd_loss
    return total, ce_loss, kd_loss


def export_student_onnx(
    student: nn.Module, onnx_path: Path, opset_version: int = 17
) -> Path:
    """Export distilled MobileNetV3-Small student to ONNX and verify ORT CPU execution."""
    model_cpu = student.to("cpu").eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})[0]
    if out.shape != (1, config.NUM_CLASSES):
        raise RuntimeError(f"Unexpected ORT output shape {out.shape}")
    return onnx_path


def _copy_to_drive(paths: list[Path], drive_dir: Path | None) -> None:
    if drive_dir is None:
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    for src in paths:
        if src.exists():
            shutil.copy2(src, drive_dir / src.name)


def run_distillation(
    teacher_backbone: str = "resnet50",
    student_backbone: str = "mobilenet_v3_small",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 3e-4,
    temperature: float = 4.0,
    alpha: float = 0.3,
    eval_split: str = "test",
    standalone_val_baseline: float = 0.8621,
    output_ckpt: Path = Path("models/mobilenet_v3_small_distilled.pt"),
    output_onnx: Path = Path("models/mobilenet_v3_small_distilled.onnx"),
    drive_dir: Path | None = None,
    output_json: Path = Path("reports/day12_distillation.json"),
) -> dict[str, Any]:
    """Distill frozen ResNet-50 teacher into MobileNetV3-Small student for 20 epochs."""
    print(f"[KD] Resolving teacher weights for {teacher_backbone}...", flush=True)
    artifacts = resolve_model_artifacts(backbone_name=teacher_backbone)
    device = get_device()
    print(f"[KD] Loaded {artifacts.weights_path} | device={device}", flush=True)

    teacher = build_model(teacher_backbone, pretrained=False)
    teacher.load_state_dict(
        torch.load(artifacts.weights_path, map_location="cpu", weights_only=True)
    )
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = build_model(student_backbone, pretrained=True).to(device)
    train_records = load_split_records("train")
    train_loader = build_train_loader(train_records, batch_size, device)
    total_steps = len(train_loader)

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )

    best_val_top1 = -1.0
    output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    epoch_history: list[dict[str, float]] = []

    for epoch in range(epochs):
        student.train()
        running_total = 0.0
        steps = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)
            loss, _, _ = distillation_loss(
                s_logits, t_logits, y, temperature=temperature, alpha=alpha
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_total += float(loss.item())
            steps += 1
            if steps % 25 == 0 or steps == total_steps:
                print(
                    f"[KD] Epoch {epoch + 1}/{epochs} | step {steps}/{total_steps} | loss={running_total / steps:.4f}",
                    flush=True,
                )

        scheduler.step()
        val_top1 = _evaluate_pytorch_top1(student, "val", device=device)
        epoch_history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(running_total / max(1, steps), 4),
                "val_top1": round(val_top1, 4),
            }
        )
        print(
            f"[KD] Epoch {epoch + 1}/{epochs} | loss={running_total / max(1, steps):.4f} | val_top1={val_top1:.4f}",
            flush=True,
        )

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            torch.save(student.state_dict(), output_ckpt)
            _copy_to_drive([output_ckpt], drive_dir)

    student.load_state_dict(
        torch.load(output_ckpt, map_location="cpu", weights_only=True)
    )
    pt_test_top1 = _evaluate_pytorch_top1(student, eval_split, device=device)
    export_student_onnx(student, output_onnx)
    ort_test_top1 = _evaluate_ort_top1(output_onnx, eval_split)

    report: dict[str, Any] = {
        "hardware": {"platform": platform.platform(), "device": str(device)},
        "teacher_backbone": teacher_backbone,
        "student_backbone": student_backbone,
        "epochs": epochs,
        "temperature": temperature,
        "alpha": alpha,
        "eval_split": eval_split,
        "standalone_student_val_top1": standalone_val_baseline,
        "best_val_top1": round(best_val_top1, 4),
        "val_delta_vs_standalone": round(best_val_top1 - standalone_val_baseline, 4),
        "test_top1_pytorch": round(pt_test_top1, 4),
        "test_top1_onnx": round(ort_test_top1, 4),
        "student_params": sum(p.numel() for p in student.parameters()),
        "pt_size_mb": round(output_ckpt.stat().st_size / (1024 * 1024), 2),
        "onnx_size_mb": round(output_onnx.stat().st_size / (1024 * 1024), 2),
        "epoch_history": epoch_history,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _copy_to_drive([output_ckpt, output_onnx, output_json], drive_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 12: ResNet-50 -> MobileNetV3-Small knowledge distillation"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--eval-split", default="test", choices=["val", "test"])
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument(
        "--output-json", type=Path, default=Path("reports/day12_distillation.json")
    )
    args = parser.parse_args()

    res = run_distillation(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        temperature=args.temperature,
        alpha=args.alpha,
        eval_split=args.eval_split,
        drive_dir=args.drive_dir,
        output_json=args.output_json,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
