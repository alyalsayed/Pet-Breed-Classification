"""Synthetic unit tests for Day 13: batch scoring, drift detectors, and Evidently reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from pet_breed_classification import config
from pet_breed_classification.data import transforms as features
from pet_breed_classification.monitoring.batch_score import run_batch_scoring
from pet_breed_classification.monitoring.drift import (
    calibrate_drift_thresholds,
    compute_domain_classifier_auc,
    compute_mmd_rbf,
    compute_pixel_stats,
    detect_confidence_drift,
    detect_pixel_drift,
    evaluate_batch_drift,
    wilson_ci_95,
)
from pet_breed_classification.monitoring.evidently_report import (
    generate_evidently_report,
)
from pet_breed_classification.monitoring.scorecard import build_detector_scorecard


def test_pixel_stats_distinguish_sharp_vs_dark_blurred():
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[::2, ::2] = 240
    sharp_img = Image.fromarray(arr)
    dark_blur = sharp_img.point(lambda p: int(p * 0.2)).filter(
        ImageFilter.GaussianBlur(radius=3)
    )

    s_sharp = compute_pixel_stats(sharp_img)
    s_blur = compute_pixel_stats(dark_blur)
    assert s_sharp["brightness"] > s_blur["brightness"]
    assert s_sharp["sharpness"] > s_blur["sharpness"]


def test_embedding_pixel_and_confidence_drift_detectors():
    rng = np.random.default_rng(42)
    ref_emb = rng.normal(0.0, 1.0, size=(60, 16))
    same_emb = rng.normal(0.0, 1.0, size=(60, 16))
    shifted_emb = rng.normal(2.5, 1.0, size=(60, 16))

    assert compute_mmd_rbf(ref_emb, same_emb) < 0.05
    assert compute_mmd_rbf(ref_emb, shifted_emb) > 0.2
    assert compute_domain_classifier_auc(ref_emb, shifted_emb) > 0.9

    ref_pix = [
        {"brightness": 0.5 + 0.01 * i, "contrast": 0.2, "sharpness": 0.05}
        for i in range(30)
    ]
    cur_pix = [
        {"brightness": 0.1 + 0.01 * i, "contrast": 0.05, "sharpness": 0.001}
        for i in range(30)
    ]
    pix_res = detect_pixel_drift(ref_pix, cur_pix)
    assert pix_res["drifted"] is True

    conf_res = detect_confidence_drift(
        np.full(30, 0.95),
        np.full(30, 0.45),
        np.zeros(30),
        np.ones(30),
    )
    assert conf_res["drifted"] is True
    assert conf_res["cur_abstention_rate"] == 1.0


def test_evaluate_batch_drift_logs_separate_outputs(tmp_path: Path):
    rng = np.random.default_rng(42)
    ref_recs = [
        {
            "confidence": 0.95,
            "decision": "accepted",
            "pixel_stats": {"brightness": 0.5, "contrast": 0.2, "sharpness": 0.05},
        }
        for _ in range(25)
    ]
    cur_recs = [
        {
            "confidence": 0.40,
            "decision": "uncertain",
            "pixel_stats": {"brightness": 0.1, "contrast": 0.05, "sharpness": 0.002},
        }
        for _ in range(25)
    ]

    res = evaluate_batch_drift(
        ref_records=ref_recs,
        cur_records=cur_recs,
        ref_embeddings=rng.normal(0.0, 1.0, size=(25, 8)),
        cur_embeddings=rng.normal(2.0, 1.0, size=(25, 8)),
        batch_tag="smoke",
        history_path=tmp_path / "drift_history.jsonl",
        latest_path=tmp_path / "latest_drift.json",
    )
    assert (tmp_path / "drift_history.jsonl").exists()
    assert (tmp_path / "latest_drift.json").exists()
    assert set(
        ["decision", "embedding_drift", "pixel_drift", "confidence_drift"]
    ).issubset(res.keys())
    assert res["decision"]["input_drift_detected"] is True
    assert res["decision"]["retraining_recommended"] is True

    # Benign pixel shift (brightness only) -> input drift only, no retraining
    same_emb = rng.normal(0.0, 1.0, size=(40, 8))
    ref_benign = [
        {
            "confidence": 0.95,
            "decision": "accepted",
            "pixel_stats": {"brightness": 0.5, "contrast": 0.2, "sharpness": 0.05},
        }
        for _ in range(40)
    ]
    cur_benign = [
        {
            "confidence": 0.95,
            "decision": "accepted",
            "pixel_stats": {"brightness": 0.8, "contrast": 0.2, "sharpness": 0.05},
        }
        for _ in range(40)
    ]
    benign_res = evaluate_batch_drift(
        ref_records=ref_benign,
        cur_records=cur_benign,
        ref_embeddings=same_emb,
        cur_embeddings=same_emb,
        batch_tag="benign",
        history_path=None,
        latest_path=None,
    )
    assert benign_res["pixel_drift"]["drifted"] is True
    assert benign_res["decision"]["input_drift_detected"] is True
    assert benign_res["decision"]["retraining_recommended"] is False


def test_calibration_bonferroni_and_min_ks_guard(monkeypatch, tmp_path: Path):
    rng = np.random.default_rng(42)
    val_emb = rng.normal(0.0, 1.0, size=(80, 8))
    val_recs = [
        {
            "confidence": float(rng.uniform(0.85, 0.99)),
            "decision": "accepted",
            "pixel_stats": {
                "brightness": float(rng.uniform(0.4, 0.6)),
                "contrast": 0.2,
                "sharpness": 0.05,
            },
        }
        for _ in range(80)
    ]
    cal = calibrate_drift_thresholds(
        val_recs, val_emb, batch_size=30, num_pairs=15, auc_pairs=10, quantile=0.99
    )
    assert cal["val_sample_count"] == 80
    assert cal["mmd_threshold"] >= 0.0
    assert 0.5 <= cal["auc_threshold"] <= 1.0
    assert cal["pixel_min_ks"] > 0.0

    # Wilson 95% CI check (0/50 -> [0.0, 0.0713])
    lo, hi = wilson_ci_95(0, 50)
    assert lo == 0.0
    assert hi == pytest.approx(0.0713, abs=0.001)

    # Out-of-fold domain AUC on identical distribution must stay near 0.5 (no leakage)
    auc_null = compute_domain_classifier_auc(
        rng.normal(0.0, 1.0, size=(60, 16)),
        rng.normal(0.0, 1.0, size=(60, 16)),
    )
    assert auc_null < 0.7

    r_pix = [
        {"brightness": i / 100.0, "contrast": 0.2, "sharpness": 0.05}
        for i in range(100)
    ]
    c_pix = [
        {"brightness": (i + 0.2) / 100.0, "contrast": 0.2, "sharpness": 0.05}
        for i in range(100)
    ]
    pix_small = detect_pixel_drift(r_pix, c_pix, p_threshold=0.01, min_ks=0.15)
    assert pix_small["corrected_p_threshold"] == pytest.approx(0.01 / 3.0, abs=1e-6)
    assert pix_small["min_ks"] == 0.15
    assert pix_small["max_ks_stat"] < 0.15
    assert pix_small["drifted"] is False

    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(img_path)
    fake_split = [
        {
            "image_id": f"id_{i}",
            "path": str(img_path),
            "class_index": i % config.NUM_CLASSES,
        }
        for i in range(600)
    ]
    fake_corr = tmp_path / "corrupted.json"
    fake_corr.write_text(
        json.dumps(
            [
                {
                    "image_id": f"id_{i}",
                    "path": str(img_path),
                    "class_index": i % config.NUM_CLASSES,
                    "corruption": "gaussian_blur",
                    "severity": 1,
                }
                for i in range(600)
            ]
        ),
        encoding="utf-8",
    )

    class DummyModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.ones((x.shape[0], config.NUM_CLASSES), dtype=torch.float32)

    monkeypatch.setattr(
        "pet_breed_classification.monitoring.scorecard.load_api_state",
        lambda **kw: {
            "model": DummyModel(),
            "device": torch.device("cpu"),
            "transform": features.get_eval_transform(),
            "temperature": 1.0,
            "threshold": 0.5,
        },
    )
    monkeypatch.setattr(
        "pet_breed_classification.monitoring.scorecard.load_split_records",
        lambda s: fake_split,
    )

    cache_dir = tmp_path / "cache"
    sc = build_detector_scorecard(
        sample_per_slice=10,
        num_clean_folds=50,
        corrupted_manifest=fake_corr,
        cache_dir=cache_dir,
        output_json=tmp_path / "scorecard.json",
    )
    assert sc["num_clean_folds"] == 50
    assert sc["disjoint_clean_folds"] is True
    assert (cache_dir / "clean_test.npz").exists()
    assert (cache_dir / "gaussian_blur_s1.npz").exists()
    assert "wilson_95_ci" in sc["clean_false_alarms"]["retraining_recommended"]
    slice_row = sc["corruption_slices"][0]
    assert slice_row["matched_clean_images"] == 600
    assert slice_row["num_batches"] == 50
    assert "wilson_95_ci" in slice_row["retraining_detection"]
    assert slice_row["accuracy_drop_pp"] == 0.0
    assert "retraining_evaluation" in sc


def test_run_batch_scoring_and_evidently_report(monkeypatch, tmp_path: Path):
    img_paths = []
    for i in range(6):
        p = tmp_path / f"img_{i}.jpg"
        Image.new("RGB", (64, 64), (30 * i, 100, 150)).save(p)
        img_paths.append(
            {
                "image_id": f"img_{i}",
                "path": str(p),
                "class_index": i % config.NUM_CLASSES,
            }
        )

    class DummyModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.ones((x.shape[0], config.NUM_CLASSES), dtype=torch.float32)

    monkeypatch.setattr(
        "pet_breed_classification.monitoring.batch_score.load_api_state",
        lambda **kw: {
            "model": DummyModel(),
            "device": torch.device("cpu"),
            "transform": features.get_eval_transform(),
            "index_to_breed": {0: "Abyssinian"},
            "temperature": 1.0,
            "threshold": 0.5,
            "source": "mock",
        },
    )
    monkeypatch.setattr(
        "pet_breed_classification.monitoring.batch_score.load_split_records",
        lambda split: img_paths,
    )

    out_dir = tmp_path / "scoring"
    ref_sum = run_batch_scoring(
        split="test", num_images=6, batch_size=3, tag="clean_ref", output_dir=out_dir
    )
    assert ref_sum["num_images"] == 6
    assert (out_dir / "scores_clean_ref.jsonl").exists()
    assert (out_dir / "embeddings_clean_ref.npy").exists()

    # Run second batch triggering drift check (isolated to tmp_path)
    cur_sum = run_batch_scoring(
        split="test",
        num_images=6,
        batch_size=3,
        tag="cur",
        output_dir=out_dir,
        ref_tag="clean_ref",
        history_path=tmp_path / "drift_history.jsonl",
        latest_path=tmp_path / "latest_drift.json",
    )
    assert "drift_check" in cur_sum

    # Verify Evidently HTML generation
    recs = [
        json.loads(line)
        for line in (out_dir / "scores_clean_ref.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    html_path = generate_evidently_report(
        recs, recs, output_html=tmp_path / "evidently.html"
    )
    assert html_path.exists() and html_path.stat().st_size > 1000
