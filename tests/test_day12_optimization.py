"""Synthetic unit tests for Day 12: QAT QDQ export, KD loss/direction, and unified benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from pet_breed_classification.models.architecture import build_model
from pet_breed_classification.optimization.benchmark_summary import (
    build_unified_benchmark,
)
from pet_breed_classification.optimization.distillation import distillation_loss
from pet_breed_classification.optimization.qat import (
    export_qat_qdq_onnx,
    prepare_qat_model,
)


def test_distillation_loss_kl_direction_and_zero_when_equal():
    logits = torch.tensor([[2.0, -1.0, 0.5], [0.1, 1.5, -0.3]], dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.long)

    total_eq, ce_eq, kd_eq = distillation_loss(
        logits, logits, targets, temperature=4.0, alpha=0.3
    )
    assert float(kd_eq.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(total_eq.item()) == pytest.approx(0.3 * float(ce_eq.item()), abs=1e-6)

    # Asymmetric KL(teacher || student) check: F.kl_div(log_softmax(s/T), softmax(t/T)) * T^2
    student = torch.tensor(
        [[1.0, 0.0, -1.0], [0.2, 0.8, 0.0]], dtype=torch.float32, requires_grad=True
    )
    teacher = torch.tensor([[3.0, -2.0, 0.0], [-1.0, 2.0, 0.5]], dtype=torch.float32)
    total, ce, kd = distillation_loss(
        student, teacher, targets, temperature=4.0, alpha=0.3
    )
    expected_kd = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(student / 4.0, dim=1),
        torch.nn.functional.softmax(teacher / 4.0, dim=1),
        reduction="batchmean",
    ) * (4.0**2)
    assert float(kd.item()) == pytest.approx(float(expected_kd.item()), rel=1e-5)
    assert float(kd.item()) > 0.0
    assert float(total.item()) == pytest.approx(
        0.3 * float(ce.item()) + 0.7 * float(kd.item()), rel=1e-5
    )

    total.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()


def test_distillation_updates_student_and_keeps_teacher_frozen():
    teacher = build_model("resnet18", pretrained=False).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = build_model("mobilenet_v3_small", pretrained=False).train()

    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([3, 12], dtype=torch.long)
    with torch.no_grad():
        t_logits = teacher(x)
    s_logits = student(x)
    loss, _, _ = distillation_loss(s_logits, t_logits, y, temperature=4.0, alpha=0.3)
    loss.backward()

    assert any(p.grad is not None for p in student.parameters())
    assert all(p.grad is None for p in teacher.parameters())


def test_qat_fx_prepare_and_qdq_onnx_export(tmp_path: Path):
    model = build_model("resnet18", pretrained=False)
    qat_model = prepare_qat_model(model)
    x = torch.randn(1, 3, 224, 224)
    _ = qat_model(x)

    onnx_path = tmp_path / "resnet18_qat.onnx"
    info = export_qat_qdq_onnx(qat_model, onnx_path)
    assert onnx_path.exists()
    assert info["qdq_ops_present"] is True
    assert info["quantize_linear_count"] > 0
    assert info["dequantize_linear_count"] > 0


def test_build_unified_benchmark_aggregates_variants(tmp_path: Path):
    reports_dir = tmp_path / "reports"
    models_dir = tmp_path / "models"
    reports_dir.mkdir()
    models_dir.mkdir()

    (reports_dir / "cpu_benchmark_day10.json").write_text(
        json.dumps(
            {
                "backends": {
                    "onnxruntime_cpu": {
                        "size_mb": 89.89,
                        "p50_ms": 33.68,
                        "p95_ms": 36.18,
                        "throughput_rps": 30.98,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "day12_qat.json").write_text(
        json.dumps(
            {
                "eval_split": "test",
                "qat_test_top1": 0.9055,
                "onnx_size_mb": 90.10,
                "latency_cpu_ort": {
                    "p50_ms": 35.0,
                    "p95_ms": 38.0,
                    "throughput_rps": 28.5,
                },
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "day12_distillation.json").write_text(
        json.dumps(
            {"eval_split": "test", "test_top1_onnx": 0.8810, "onnx_size_mb": 6.12}
        ),
        encoding="utf-8",
    )

    out_json = reports_dir / "day12_benchmark.json"
    summary = build_unified_benchmark(
        reports_dir=reports_dir,
        models_dir=models_dir,
        measure_local_onnx=False,
        output_json=out_json,
    )
    assert out_json.exists()
    names = [v["variant"] for v in summary["variants"]]
    assert "ONNX Runtime FP32" in names
    assert "INT8 QAT (FX QDQ ONNX)" in names
    assert "Distilled MobileNetV3-Small (KD)" in names
