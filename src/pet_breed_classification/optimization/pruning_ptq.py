"""Day 11 optimizations: physical structured pruning and symmetric INT8 PTQ."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
import torch.nn as nn

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.models.architecture import build_model
from pet_breed_classification.registry.resolver import resolve_model_artifacts

DEFAULT_EXCLUDED_ONNX_NODES = ["/conv1/Conv", "/fc/Gemm"]


class PetCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader yielding preprocessed validation images for INT8 PTQ."""

    def __init__(self, input_name: str, split: str = "val", max_images: int = 128) -> None:
        self.input_name = input_name
        self.records = load_split_records(split)[:max_images]
        self.eval_tf = features.get_eval_transform()
        self._iter = iter(self.records)

    def get_next(self) -> dict[str, np.ndarray] | None:
        rec = next(self._iter, None)
        if rec is None:
            return None
        img = features.load_image(Path(rec["path"]))
        tensor = self.eval_tf(img).unsqueeze(0).numpy().astype(np.float32)
        return {self.input_name: tensor}

    def rewind(self) -> None:
        self._iter = iter(self.records)


def _summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(mean_ms, 2),
        "throughput_rps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _evaluate_pytorch_top1(
    model: nn.Module,
    split: str,
    max_images: int | None = None,
    device: torch.device | None = None,
) -> float:
    records = load_split_records(split)
    if max_images is not None:
        records = records[:max_images]
    eval_tf = features.get_eval_transform()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    model.eval()
    correct = 0
    total = 0
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            chunk = records[i : i + batch_size]
            tensors = torch.stack([eval_tf(features.load_image(Path(r["path"]))) for r in chunk]).to(dev)
            targets = torch.tensor([int(r["class_index"]) for r in chunk], dtype=torch.long)
            preds = model(tensors).argmax(dim=1).cpu()
            correct += int((preds == targets).sum().item())
            total += len(chunk)
    return correct / max(total, 1)


def _evaluate_ort_top1(onnx_path: Path, split: str, max_images: int | None = None) -> float:
    records = load_split_records(split)
    if max_images is not None:
        records = records[:max_images]
    eval_tf = features.get_eval_transform()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    correct = 0
    total = 0
    batch_size = 32
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        tensors = torch.stack([eval_tf(features.load_image(Path(r["path"]))) for r in chunk]).numpy()
        targets = np.array([int(r["class_index"]) for r in chunk], dtype=np.int64)
        logits = session.run(None, {input_name: tensors})[0]
        preds = np.argmax(logits, axis=1)
        correct += int((preds == targets).sum())
        total += len(chunk)
    return correct / max(total, 1)


def _compute_ort_logit_error(
    fp32_onnx_path: Path,
    quant_onnx_path: Path,
    split: str = "val",
    max_images: int = 32,
) -> dict[str, float]:
    records = load_split_records(split)[:max_images]
    eval_tf = features.get_eval_transform()
    tensors = torch.stack([eval_tf(features.load_image(Path(r["path"]))) for r in records]).numpy()

    fp32_sess = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    q_sess = ort.InferenceSession(str(quant_onnx_path), providers=["CPUExecutionProvider"])
    in_name = fp32_sess.get_inputs()[0].name

    fp32_logits = fp32_sess.run(None, {in_name: tensors})[0]
    q_logits = q_sess.run(None, {in_name: tensors})[0]

    diff = np.abs(fp32_logits - q_logits)
    cos = np.sum(fp32_logits * q_logits, axis=1) / (
        np.linalg.norm(fp32_logits, axis=1) * np.linalg.norm(q_logits, axis=1) + 1e-12
    )
    return {
        "mean_abs_diff": round(float(diff.mean()), 4),
        "max_abs_diff": round(float(diff.max()), 4),
        "cosine_sim_mean": round(float(cos.mean()), 4),
    }


def _slice_bn(bn: nn.BatchNorm2d, keep_idx: torch.Tensor) -> nn.BatchNorm2d:
    """Create a physically smaller BatchNorm2d keeping only ``keep_idx`` channels."""
    new_bn = nn.BatchNorm2d(
        num_features=len(keep_idx),
        eps=bn.eps,
        momentum=bn.momentum,
        affine=bn.affine,
        track_running_stats=bn.track_running_stats,
    )
    with torch.no_grad():
        if bn.affine:
            new_bn.weight.copy_(bn.weight[keep_idx])
            new_bn.bias.copy_(bn.bias[keep_idx])
        if bn.track_running_stats:
            new_bn.running_mean.copy_(bn.running_mean[keep_idx])
            new_bn.running_var.copy_(bn.running_var[keep_idx])
            new_bn.num_batches_tracked.copy_(bn.num_batches_tracked)
    return new_bn


def _slice_conv(
    conv: nn.Conv2d,
    in_idx: torch.Tensor | None = None,
    out_idx: torch.Tensor | None = None,
) -> nn.Conv2d:
    """Create a physically smaller Conv2d by slicing input and/or output channels."""
    in_c = len(in_idx) if in_idx is not None else conv.in_channels
    out_c = len(out_idx) if out_idx is not None else conv.out_channels
    new_conv = nn.Conv2d(
        in_channels=in_c,
        out_channels=out_c,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        w = conv.weight
        if out_idx is not None:
            w = w[out_idx]
        if in_idx is not None:
            w = w[:, in_idx]
        new_conv.weight.copy_(w)
        if conv.bias is not None:
            b = conv.bias[out_idx] if out_idx is not None else conv.bias
            new_conv.bias.copy_(b)
    return new_conv


def _l2_keep_indices(conv: nn.Conv2d, sparsity_amount: float) -> torch.Tensor:
    """Return sorted indices of output channels to keep based on L2 filter norm."""
    norms = conv.weight.detach().reshape(conv.out_channels, -1).norm(p=2, dim=1)
    num_keep = max(1, int(round(conv.out_channels * (1.0 - sparsity_amount))))
    _, top_idx = torch.topk(norms, k=num_keep, largest=True)
    return torch.sort(top_idx).values


def physically_prune_resnet50_bottlenecks(
    model: nn.Module,
    sparsity_amount: float,
) -> tuple[nn.Module, list[str]]:
    """Physically prune internal bottleneck channels (conv1->bn1->conv2->bn2->conv3).

    Stem (conv1), downsample projections, bn3, and fc head are preserved untouched so
    all residual skip connections and output dimensions remain valid.
    """
    pruned_layers: list[str] = []
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(model, layer_name, None)
        if stage is None:
            continue
        for block_idx, block in enumerate(stage):
            if not (hasattr(block, "conv1") and hasattr(block, "conv2") and hasattr(block, "conv3")):
                continue
            keep1 = _l2_keep_indices(block.conv1, sparsity_amount)
            keep2 = _l2_keep_indices(block.conv2, sparsity_amount)

            block.conv1 = _slice_conv(block.conv1, out_idx=keep1)
            block.bn1 = _slice_bn(block.bn1, keep1)
            block.conv2 = _slice_conv(block.conv2, in_idx=keep1, out_idx=keep2)
            block.bn2 = _slice_bn(block.bn2, keep2)
            block.conv3 = _slice_conv(block.conv3, in_idx=keep2)

            pruned_layers.append(f"{layer_name}.{block_idx}.conv1/conv2/conv3")
    return model, pruned_layers


def recalibrate_bn(
    model: nn.Module,
    num_images: int = 256,
    device: torch.device | None = None,
) -> int:
    """Recalibrate BatchNorm running stats on training data only without updating weights."""
    records = load_split_records("train")[:num_images]
    if not records:
        return 0
    eval_tf = features.get_eval_transform()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()

    model.train()
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            chunk = records[i : i + batch_size]
            tensors = torch.stack([eval_tf(features.load_image(Path(r["path"]))) for r in chunk]).to(dev)
            _ = model(tensors)
    model.eval()
    return len(records)


def _finetune_pruned_model(
    model: nn.Module,
    epochs: int,
    lr: float = 1e-4,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> None:
    """Optionally fine-tune the physically pruned model on the training split."""
    if epochs <= 0:
        return
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    records = load_split_records("train")
    eval_tf = features.get_eval_transform()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    rng = np.random.default_rng(config.SPLIT_SEED)
    for epoch in range(epochs):
        model.train()
        indices = rng.permutation(len(records))
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            chunk = [records[int(j)] for j in batch_idx]
            x = torch.stack([eval_tf(features.load_image(Path(r["path"]))) for r in chunk]).to(dev)
            y = torch.tensor([int(r["class_index"]) for r in chunk], dtype=torch.long, device=dev)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        print(f"Fine-tune epoch {epoch + 1}/{epochs} complete.")
    model.eval()


def apply_structured_pruning(
    backbone_name: str = "resnet50",
    sparsity_amount: float = 0.25,
    output_path: Path = Path("models/resnet50_pruned_struct.pt"),
    eval_split: str = "test",
    max_eval_images: int | None = None,
    bn_recalib_images: int = 256,
    finetune_epochs: int = 0,
    num_runs: int = 60,
) -> dict[str, Any]:
    """Physically prune ResNet-50 internal bottleneck channels, recalibrate BN, and benchmark."""
    artifacts = resolve_model_artifacts(backbone_name=backbone_name)
    eval_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_model = build_model(backbone_name, pretrained=False)
    base_model.load_state_dict(torch.load(artifacts.weights_path, map_location="cpu", weights_only=True))
    base_params = sum(p.numel() for p in base_model.parameters())
    baseline_top1 = _evaluate_pytorch_top1(base_model, eval_split, max_images=max_eval_images, device=eval_device)

    pruned_model = build_model(backbone_name, pretrained=False)
    pruned_model.load_state_dict(torch.load(artifacts.weights_path, map_location="cpu", weights_only=True))
    pruned_model, pruned_layers = physically_prune_resnet50_bottlenecks(pruned_model, sparsity_amount)

    recalibrated_count = recalibrate_bn(pruned_model, num_images=bn_recalib_images, device=eval_device)
    if finetune_epochs > 0:
        _finetune_pruned_model(pruned_model, epochs=finetune_epochs, device=eval_device)

    pruned_model.to("cpu")
    pruned_model.eval()
    pruned_params = sum(p.numel() for p in pruned_model.parameters())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pruned_model, output_path)

    # Verify saved model reload and forward-pass parity
    reloaded = torch.load(output_path, map_location="cpu", weights_only=False)
    reloaded.eval()
    dummy = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    with torch.no_grad():
        out_orig = pruned_model(dummy)
        out_reload = reloaded(dummy)
    assert out_orig.shape == (2, config.NUM_CLASSES), f"Unexpected output shape: {out_orig.shape}"
    assert torch.allclose(out_orig, out_reload, atol=1e-5), "Reloaded pruned model output mismatch!"

    pruned_top1 = _evaluate_pytorch_top1(reloaded, eval_split, max_images=max_eval_images, device=eval_device)
    print(
        f"Physical pruning complete: {base_params:,} -> {pruned_params:,} params "
        f"({base_size_mb} MB -> {pruned_size_mb if 'pruned_size_mb' in locals() else round(output_path.stat().st_size / (1024 * 1024), 2)} MB), "
        f"{eval_split} Top-1={pruned_top1:.4f} (baseline={baseline_top1:.4f})",
        flush=True,
    )

    # Measure CPU latency consistently on CPU
    reloaded.to("cpu")
    sample = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    with torch.no_grad():
        for _ in range(10):
            _ = reloaded(sample)
        latencies = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = reloaded(sample)
            latencies.append((time.perf_counter() - t0) * 1000.0)

    base_size_mb = round(Path(artifacts.weights_path).stat().st_size / (1024 * 1024), 2)
    pruned_size_mb = round(output_path.stat().st_size / (1024 * 1024), 2)

    return {
        "technique": "physical_structured_pruning_l2_bottleneck",
        "real_channel_reduction": True,
        "target_channel_sparsity": sparsity_amount,
        "excluded_layers": ["conv1_stem", "downsample", "bn3", "fc"],
        "pruned_blocks_count": len(pruned_layers),
        "pruned_layers_sample": pruned_layers[:3],
        "bn_recalibrated_train_images": recalibrated_count,
        "finetune_epochs": finetune_epochs,
        "eval_device": str(eval_device),
        "seed": config.SPLIT_SEED,
        "baseline_params": base_params,
        "pruned_params": pruned_params,
        "param_reduction_pct": round((1.0 - pruned_params / max(base_params, 1)) * 100.0, 2),
        "eval_split": eval_split,
        "baseline_top1": round(baseline_top1, 4),
        "pruned_top1": round(pruned_top1, 4),
        "top1_delta": round(pruned_top1 - baseline_top1, 4),
        "baseline_size_mb": base_size_mb,
        "size_mb": pruned_size_mb,
        "weights_path": str(output_path),
        "cpu_latency": _summarize_latencies(latencies),
    }


def _quantize_onnx_variant(
    preproc_path: Path,
    out_path: Path,
    input_name: str,
    calibration_split: str,
    calibration_images: int,
    calibrate_method: CalibrationMethod,
    activation_type: QuantType,
    nodes_to_exclude: list[str],
) -> None:
    reader = PetCalibrationDataReader(
        input_name=input_name,
        split=calibration_split,
        max_images=calibration_images,
    )
    quantize_static(
        model_input=str(preproc_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=activation_type,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=calibrate_method,
        nodes_to_exclude=nodes_to_exclude,
    )


def run_int8_ptq(
    fp32_onnx_path: Path = Path("models/resnet50_best.onnx"),
    int8_onnx_path: Path = Path("models/model_int8_improved.onnx"),
    calibration_split: str = "val",
    calibration_images: int = 64,
    eval_split: str = "test",
    max_eval_images: int | None = None,
    nodes_to_exclude: list[str] | None = None,
    baseline_fp32_top1: float | None = 0.9062,
    num_runs: int = 60,
) -> dict[str, Any]:
    """Compare QInt8 PTQ variants on val only, select best, and evaluate once on test."""
    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    preproc_path = int8_onnx_path.with_name(f"{fp32_onnx_path.stem}_preproc.onnx")
    excluded = list(nodes_to_exclude) if nodes_to_exclude is not None else list(DEFAULT_EXCLUDED_ONNX_NODES)

    print("Preprocessing FP32 ONNX for INT8 quantization...", flush=True)
    quant_pre_process(str(fp32_onnx_path), str(preproc_path))
    sess = ort.InferenceSession(str(preproc_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    candidates: dict[str, tuple[CalibrationMethod, list[str]]] = {
        "qint8_minmax_all": (CalibrationMethod.MinMax, []),
        "qint8_minmax_excl": (CalibrationMethod.MinMax, excluded),
        "qint8_percentile_excl": (CalibrationMethod.Percentile, excluded),
        "qint8_entropy_excl": (CalibrationMethod.Entropy, excluded),
    }
    val_results: dict[str, dict[str, Any]] = {}
    candidate_paths: dict[str, Path] = {}

    for name, (method, excl) in candidates.items():
        print(f"Quantizing {name} ({method.name}, excl={excl}) on {calibration_images} {calibration_split} imgs...", flush=True)
        cand_path = int8_onnx_path.with_name(f"{int8_onnx_path.stem}_{name}.onnx")
        _quantize_onnx_variant(
            preproc_path=preproc_path,
            out_path=cand_path,
            input_name=input_name,
            calibration_split=calibration_split,
            calibration_images=calibration_images,
            calibrate_method=method,
            activation_type=QuantType.QInt8,
            nodes_to_exclude=excl,
        )
        val_top1 = _evaluate_ort_top1(cand_path, "val", max_images=max_eval_images)
        logit_err = _compute_ort_logit_error(fp32_onnx_path, cand_path, split="val", max_images=min(32, max_eval_images or 32))
        print(f"  -> {name}: val_top1={val_top1:.4f}, mean_abs_diff={logit_err['mean_abs_diff']}", flush=True)
        val_results[name] = {
            "calibrate_method": method.name,
            "activation_type": "QInt8",
            "weight_type": "QInt8",
            "per_channel": True,
            "excluded_nodes": excl,
            "val_top1": round(val_top1, 4),
            "logit_error_val32": logit_err,
            "size_mb": round(cand_path.stat().st_size / (1024 * 1024), 2),
        }
        candidate_paths[name] = cand_path

    preproc_path.unlink(missing_ok=True)

    best_name = max(val_results, key=lambda k: val_results[k]["val_top1"])
    print(f"Selected INT8 winner on val: {best_name} (val_top1={val_results[best_name]['val_top1']})", flush=True)
    best_path = candidate_paths[best_name]
    best_path.replace(int8_onnx_path)
    for name, p in candidate_paths.items():
        if name != best_name:
            p.unlink(missing_ok=True)

    # Evaluate selected winner once on test split
    fp32_top1 = (
        baseline_fp32_top1
        if baseline_fp32_top1 is not None and eval_split == "test" and max_eval_images is None
        else _evaluate_ort_top1(fp32_onnx_path, eval_split, max_images=max_eval_images)
    )
    print(f"Evaluating {best_name} on {eval_split} split...", flush=True)
    int8_top1 = _evaluate_ort_top1(int8_onnx_path, eval_split, max_images=max_eval_images)
    print(f"INT8 {eval_split} Top-1={int8_top1:.4f} (FP32={fp32_top1:.4f}, delta={int8_top1 - fp32_top1:+.4f})", flush=True)

    sample_np = np.random.default_rng(config.SPLIT_SEED).standard_normal(
        (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32
    )
    int8_sess = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
    int8_input = int8_sess.get_inputs()[0].name
    for _ in range(10):
        _ = int8_sess.run(None, {int8_input: sample_np})
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = int8_sess.run(None, {int8_input: sample_np})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "technique": "int8_ptq_static_qdq_symmetric",
        "selected_variant": best_name,
        "val_comparison": val_results,
        "calibration_split": calibration_split,
        "calibration_images": calibration_images,
        "excluded_nodes": val_results[best_name]["excluded_nodes"],
        "seed": config.SPLIT_SEED,
        "eval_split": eval_split,
        "fp32_onnx_top1": round(fp32_top1, 4),
        "int8_onnx_top1": round(int8_top1, 4),
        "top1_delta": round(int8_top1 - fp32_top1, 4),
        "fp32_size_mb": round(fp32_onnx_path.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": round(int8_onnx_path.stat().st_size / (1024 * 1024), 2),
        "onnx_path": str(int8_onnx_path),
        "cpu_latency": _summarize_latencies(latencies),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparsity", type=float, default=0.25)
    parser.add_argument("--bn-recalib-images", type=int, default=256)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--calib-images", type=int, default=128)
    parser.add_argument("--eval-split", default="test", choices=("val", "test"))
    parser.add_argument("--max-eval-images", type=int, default=None)
    parser.add_argument("--num-runs", type=int, default=60)
    parser.add_argument("--output-json", type=Path, default=Path("reports/cpu_optimization.json"))
    args = parser.parse_args()

    pruning_res = apply_structured_pruning(
        sparsity_amount=args.sparsity,
        eval_split=args.eval_split,
        max_eval_images=args.max_eval_images,
        bn_recalib_images=args.bn_recalib_images,
        finetune_epochs=args.finetune_epochs,
        num_runs=args.num_runs,
    )
    ptq_res = run_int8_ptq(
        calibration_images=args.calib_images,
        eval_split=args.eval_split,
        max_eval_images=args.max_eval_images,
        num_runs=args.num_runs,
    )

    report = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "gpu_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
        },
        "physical_structured_pruning": pruning_res,
        "int8_ptq_symmetric": ptq_res,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
