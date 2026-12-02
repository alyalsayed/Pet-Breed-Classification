"""Day 12: ResNet-50 Quantization-Aware Training (QAT) with QDQ ONNX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.ao.quantization import (
    FakeQuantize,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
    QConfig,
    QConfigMapping,
    disable_observer,
)
from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.models.architecture import build_model, get_device
from pet_breed_classification.optimization.pruning_ptq import (
    _evaluate_ort_top1,
    _evaluate_pytorch_top1,
    _summarize_latencies,
)
from pet_breed_classification.registry.resolver import resolve_model_artifacts


def build_qat_qconfig_mapping() -> QConfigMapping:
    """Return an ONNX-QDQ-compatible QAT QConfigMapping (non-fused FakeQuantize)."""
    qconfig = QConfig(
        activation=FakeQuantize.with_args(
            observer=MovingAverageMinMaxObserver,
            quant_min=0,
            quant_max=255,
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
        ),
        weight=FakeQuantize.with_args(
            observer=MovingAveragePerChannelMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
        ),
    )
    return QConfigMapping().set_global(qconfig)


def prepare_qat_model(
    model: nn.Module, example_input: torch.Tensor | None = None
) -> nn.Module:
    """Prepare a floating-point model for FX graph-mode QAT."""
    model.train()
    ex = (
        example_input
        if example_input is not None
        else torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    )
    return prepare_qat_fx(model, build_qat_qconfig_mapping(), ex)


def export_qat_qdq_onnx(
    qat_model: nn.Module,
    onnx_path: Path,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export a fake-quantized QAT model to ONNX QDQ (QuantizeLinear/DequantizeLinear) and verify ORT."""
    model_cpu = qat_model.to("cpu")
    model_cpu.apply(disable_observer)
    model_cpu.eval()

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

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = {node.op_type for node in onnx_model.graph.node}
    if "QuantizeLinear" not in op_types or "DequantizeLinear" not in op_types:
        raise RuntimeError(
            f"QDQ export failed: expected QuantizeLinear and DequantizeLinear in {onnx_path}, found {sorted(op_types)}"
        )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    out = sess.run(None, {input_name: dummy.numpy()})[0]
    if out.shape != (1, config.NUM_CLASSES) or not np.isfinite(out).all():
        raise RuntimeError(
            f"ORT verification failed for {onnx_path}: shape={out.shape}"
        )

    return {
        "onnx_path": str(onnx_path),
        "qdq_ops_present": True,
        "quantize_linear_count": sum(
            1 for n in onnx_model.graph.node if n.op_type == "QuantizeLinear"
        ),
        "dequantize_linear_count": sum(
            1 for n in onnx_model.graph.node if n.op_type == "DequantizeLinear"
        ),
    }


def _copy_to_drive(paths: list[Path], drive_dir: Path | None) -> None:
    if drive_dir is None:
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    for src in paths:
        if src.exists():
            shutil.copy2(src, drive_dir / src.name)


class _SplitRecordDataset(torch.utils.data.Dataset):
    """Lightweight map-style dataset for parallel DataLoader prefetching."""

    def __init__(self, records: list[dict[str, Any]], transform: Any) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img = features.load_image(Path(rec["path"]))
        return self.transform(img), int(rec["class_index"])


def build_train_loader(
    records: list[dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> torch.utils.data.DataLoader:
    """Create a shuffled DataLoader using deterministic seed and worker prefetch on CUDA."""
    gen = torch.Generator().manual_seed(config.SPLIT_SEED)
    return torch.utils.data.DataLoader(
        _SplitRecordDataset(records, features.get_eval_transform()),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=device.type == "cuda",
    )


def run_qat(
    backbone_name: str = "resnet50",
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 1e-4,
    eval_split: str = "test",
    ptq_baseline_top1: float = 0.9041,
    ptq_baseline_size_mb: float = 23.22,
    output_ckpt: Path = Path("models/resnet50_qat_best.pt"),
    output_onnx: Path = Path("models/resnet50_qat.onnx"),
    convert_pt: bool = False,
    drive_dir: Path | None = None,
    num_runs: int = 60,
    output_json: Path = Path("reports/day12_qat.json"),
) -> dict[str, Any]:
    """Train FX QAT on train split, select best checkpoint on val, export QDQ ONNX, and evaluate test."""
    print(f"[QAT] Resolving weights for {backbone_name}...", flush=True)
    artifacts = resolve_model_artifacts(backbone_name=backbone_name)
    device = get_device()
    print(f"[QAT] Loaded {artifacts.weights_path} | device={device}", flush=True)

    base_model = build_model(backbone_name, pretrained=False)
    base_model.load_state_dict(
        torch.load(artifacts.weights_path, map_location="cpu", weights_only=True)
    )
    print("[QAT] Preparing FX QAT graph...", flush=True)
    qat_model = prepare_qat_model(base_model).to(device)
    print("[QAT] FX QAT graph ready. Starting training...", flush=True)

    train_records = load_split_records("train")
    train_loader = build_train_loader(train_records, batch_size, device)
    total_steps = len(train_loader)
    optimizer = torch.optim.AdamW(qat_model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    criterion = nn.CrossEntropyLoss()

    best_val_top1 = -1.0
    output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    epoch_history: list[dict[str, float]] = []

    for epoch in range(epochs):
        qat_model.train()
        running_loss = 0.0
        steps = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(qat_model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1
            if steps % 25 == 0 or steps == total_steps:
                print(
                    f"[QAT] Epoch {epoch + 1}/{epochs} | step {steps}/{total_steps} | loss={running_loss / steps:.4f}",
                    flush=True,
                )

        scheduler.step()
        val_top1 = _evaluate_pytorch_top1(qat_model, "val", device=device)
        epoch_history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(running_loss / max(1, steps), 4),
                "val_top1": round(val_top1, 4),
            }
        )
        print(
            f"[QAT] Epoch {epoch + 1}/{epochs} | loss={running_loss / max(1, steps):.4f} | val_top1={val_top1:.4f}",
            flush=True,
        )

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            torch.save(qat_model.state_dict(), output_ckpt)
            _copy_to_drive([output_ckpt], drive_dir)

    qat_model.load_state_dict(
        torch.load(output_ckpt, map_location="cpu", weights_only=True)
    )
    qdq_info = export_qat_qdq_onnx(qat_model, output_onnx)

    if convert_pt:
        converted = convert_fx(qat_model.to("cpu").eval())
        converted_path = output_ckpt.with_name("resnet50_qat_converted.pt")
        torch.save(converted.state_dict(), converted_path)
        _copy_to_drive([converted_path], drive_dir)

    test_top1 = _evaluate_ort_top1(output_onnx, eval_split)
    onnx_size_mb = round(output_onnx.stat().st_size / (1024 * 1024), 2)

    sess = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    sample = np.random.default_rng(config.SPLIT_SEED).standard_normal(
        (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32
    )
    for _ in range(10):
        sess.run(None, {input_name: sample})
    latencies: list[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: sample})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    report: dict[str, Any] = {
        "hardware": {"platform": platform.platform(), "device": str(device)},
        "eval_split": eval_split,
        "epochs": epochs,
        "best_val_top1": round(best_val_top1, 4),
        "qat_test_top1": round(test_top1, 4),
        "ptq_baseline_top1": ptq_baseline_top1,
        "delta_vs_ptq": round(test_top1 - ptq_baseline_top1, 4),
        "onnx_size_mb": onnx_size_mb,
        "ptq_baseline_size_mb": ptq_baseline_size_mb,
        "latency_cpu_ort": _summarize_latencies(latencies),
        "qdq_export": qdq_info,
        "epoch_history": epoch_history,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _copy_to_drive([output_ckpt, output_onnx, output_json], drive_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 12: ResNet-50 QAT with QDQ ONNX export"
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--convert-pt",
        action="store_true",
        help="Optionally save convert_fx() PyTorch weights",
    )
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--num-runs", type=int, default=60)
    parser.add_argument(
        "--output-json", type=Path, default=Path("reports/day12_qat.json")
    )
    args = parser.parse_args()

    res = run_qat(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_split=args.eval_split,
        convert_pt=args.convert_pt,
        drive_dir=args.drive_dir,
        num_runs=args.num_runs,
        output_json=args.output_json,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
