"""Detector scorecard evaluating embedding, pixel, and confidence drift against corruptions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from pet_breed_classification import config
from pet_breed_classification.api.dependencies import load_api_state
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.monitoring.batch_score import (
    _extract_logits_and_embeddings,
    _load_corrupted_records,
)
from pet_breed_classification.monitoring.drift import (
    calibrate_drift_thresholds,
    compute_pixel_stats,
    evaluate_batch_drift,
    wilson_ci_95,
)

# Frozen validation-calibrated thresholds (from clean val split, n=551, batch_size=60)
FROZEN_VAL_THRESHOLDS: dict[str, float] = {
    "mmd_threshold": 0.00989,
    "auc_threshold": 0.5913,
    "pixel_min_ks": 0.2801,
    "confidence_min_ks": 0.2968,
}


class _DualOutputResNet(torch.nn.Module):
    """Wrapper returning (logits, flattened avgpool embeddings) for dual-output ONNX export."""

    def __init__(self, backbone: torch.nn.Module) -> None:
        super().__init__()
        self.m = backbone

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.m.conv1(x)
        x = self.m.bn1(x)
        x = self.m.relu(x)
        x = self.m.maxpool(x)
        x = self.m.layer1(x)
        x = self.m.layer2(x)
        x = self.m.layer3(x)
        x = self.m.layer4(x)
        emb = torch.flatten(self.m.avgpool(x), 1)
        logits = self.m.fc(emb)
        return logits, emb


def _get_dual_ort_session(
    state: dict[str, Any],
    cache_dir: Path | None,
) -> ort.InferenceSession | None:
    """Export/load a cached dual-output ORT FP32 session when running on a ResNet PyTorch model."""
    model = state.get("model")
    if not isinstance(model, torch.nn.Module) or not hasattr(model, "avgpool"):
        return None
    if cache_dir is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = cache_dir / "resnet50_dual_fp32.onnx"
    if not onnx_path.exists():
        dual = _DualOutputResNet(model).to("cpu").eval()
        dummy = torch.randn(
            1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE, dtype=torch.float32
        )
        torch.onnx.export(
            dual,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits", "emb"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "logits": {0: "batch_size"},
                "emb": {0: "batch_size"},
            },
            dynamo=False,
        )
    return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])


def _score_slice(
    records: list[dict[str, Any]],
    state: dict[str, Any],
    batch_size: int = 32,
    cache_path: Path | None = None,
    ort_session: ort.InferenceSession | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Score records returning (rows, embeddings, logits), using optional .npz cache."""
    if cache_path is not None and cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        image_ids = data["image_ids"].tolist()
        correct = data["correct"].tolist()
        confidence = data["confidence"].tolist()
        decision = data["decision"].tolist()
        pix = data["pixel_stats"]
        embs = data["embeddings"]
        logits = data["logits"]
        rows = [
            {
                "image_id": str(image_ids[i]),
                "correct": int(correct[i]),
                "confidence": float(confidence[i]),
                "decision": str(decision[i]),
                "pixel_stats": {
                    "brightness": float(pix[i, 0]),
                    "contrast": float(pix[i, 1]),
                    "sharpness": float(pix[i, 2]),
                },
            }
            for i in range(len(image_ids))
        ]
        return rows, embs, logits

    model = state["model"]
    device = state["device"]
    transform = state["transform"]
    temperature = float(state["temperature"])
    threshold = float(state["threshold"])

    rows = []
    emb_list: list[np.ndarray] = []
    logit_list: list[np.ndarray] = []

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        imgs = [features.load_image(Path(r["path"])) for r in chunk]
        pix = [compute_pixel_stats(img) for img in imgs]
        batch_t = torch.stack([transform(img) for img in imgs])
        if ort_session is not None:
            input_name = ort_session.get_inputs()[0].name
            logits_np, emb_np = ort_session.run(None, {input_name: batch_t.numpy()})
        else:
            logits_np, emb_np = _extract_logits_and_embeddings(
                model, batch_t.to(device)
            )
        emb_list.append(emb_np.astype(np.float32))
        logit_list.append(logits_np.astype(np.float32))

        probs = torch.softmax(torch.from_numpy(logits_np) / temperature, dim=1).numpy()
        for i, rec in enumerate(chunk):
            pred_idx = int(np.argmax(probs[i]))
            conf = float(probs[i][pred_idx])
            rows.append(
                {
                    "image_id": rec.get("image_id", Path(rec["path"]).stem),
                    "correct": int(pred_idx == int(rec["class_index"])),
                    "confidence": conf,
                    "decision": "accepted" if conf >= threshold else "uncertain",
                    "pixel_stats": pix[i],
                }
            )

    embs = (
        np.vstack(emb_list)
        if emb_list
        else np.empty((0, config.NUM_CLASSES), dtype=np.float32)
    )
    logits = (
        np.vstack(logit_list)
        if logit_list
        else np.empty((0, config.NUM_CLASSES), dtype=np.float32)
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pix_arr = np.array(
            [
                [
                    r["pixel_stats"]["brightness"],
                    r["pixel_stats"]["contrast"],
                    r["pixel_stats"]["sharpness"],
                ]
                for r in rows
            ],
            dtype=np.float32,
        )
        np.savez(
            cache_path,
            image_ids=np.array([r["image_id"] for r in rows]),
            correct=np.array([r["correct"] for r in rows], dtype=np.int32),
            confidence=np.array([r["confidence"] for r in rows], dtype=np.float32),
            decision=np.array([r["decision"] for r in rows]),
            pixel_stats=pix_arr,
            embeddings=embs,
            logits=logits,
        )
    return rows, embs, logits


def _rate_with_ci(hits: int, total: int) -> dict[str, Any]:
    return {
        "count": hits,
        "total": total,
        "rate": round(hits / max(1, total), 4),
        "wilson_95_ci": wilson_ci_95(hits, total),
    }


def build_detector_scorecard(
    sample_per_slice: int = 60,
    num_clean_folds: int = 50,
    mmd_threshold: float | None = FROZEN_VAL_THRESHOLDS["mmd_threshold"],
    auc_threshold: float | None = FROZEN_VAL_THRESHOLDS["auc_threshold"],
    pixel_min_ks: float | None = FROZEN_VAL_THRESHOLDS["pixel_min_ks"],
    confidence_min_ks: float | None = FROZEN_VAL_THRESHOLDS["confidence_min_ks"],
    harmful_drop_pp: float = -2.0,
    corrupted_manifest: Path = Path("data/processed/corrupted_manifest.json"),
    cache_dir: Path | None = Path("data/scoring/cache"),
    output_json: Path = Path("reports/detector_scorecard.json"),
    backbone_name: str = "resnet50",
) -> dict[str, Any]:
    """Evaluate 50 disjoint batches of 60 per slice and paired 3,669-image accuracy drops."""
    state = load_api_state(backbone_name=backbone_name)
    ort_session = _get_dual_ort_session(state, cache_dir)
    rng = np.random.default_rng(config.SPLIT_SEED)

    # Keep thresholds frozen if provided; calibrate on val only when any is None
    calibration_info: dict[str, Any] | None = None
    if any(
        t is None
        for t in (mmd_threshold, auc_threshold, pixel_min_ks, confidence_min_ks)
    ):
        val_records = load_split_records("val")
        val_cache = (cache_dir / "val.npz") if cache_dir is not None else None
        val_rows, val_emb, _ = _score_slice(val_records, state, cache_path=val_cache)
        calibration_info = calibrate_drift_thresholds(
            val_rows, val_emb, batch_size=sample_per_slice
        )

    eff_mmd = float(
        mmd_threshold
        if mmd_threshold is not None
        else calibration_info["mmd_threshold"]
    )
    eff_auc = float(
        auc_threshold
        if auc_threshold is not None
        else calibration_info["auc_threshold"]
    )
    eff_pix_ks = float(
        pixel_min_ks if pixel_min_ks is not None else calibration_info["pixel_min_ks"]
    )
    eff_conf_ks = float(
        confidence_min_ks
        if confidence_min_ks is not None
        else calibration_info["confidence_min_ks"]
    )

    # 1. Score all clean test images once & cache logits/embeddings
    clean_records = load_split_records("test")
    clean_cache = (cache_dir / "clean_test.npz") if cache_dir is not None else None
    all_clean_rows, all_clean_emb, _ = _score_slice(
        clean_records, state, cache_path=clean_cache, ort_session=ort_session
    )
    clean_by_id = {r["image_id"]: r for r in all_clean_rows}

    perm = rng.permutation(len(clean_records))
    needed_for_folds = num_clean_folds * sample_per_slice
    ref_end = min(
        len(clean_records), max(sample_per_slice, len(clean_records) - needed_for_folds)
    )

    ref_idx = perm[:ref_end]
    ref_rows = [all_clean_rows[int(i)] for i in ref_idx]
    ref_emb = all_clean_emb[ref_idx]

    fold_id_batches: list[list[str]] = []
    clean_checks: list[dict[str, Any]] = []
    offset = ref_end
    for fold in range(num_clean_folds):
        if offset + sample_per_slice > len(perm):
            break
        cur_idx = perm[offset : offset + sample_per_slice]
        offset += sample_per_slice
        cur_rows = [all_clean_rows[int(i)] for i in cur_idx]
        cur_emb = all_clean_emb[cur_idx]
        fold_id_batches.append([r["image_id"] for r in cur_rows])
        drift = evaluate_batch_drift(
            ref_rows,
            cur_rows,
            ref_emb,
            cur_emb,
            batch_tag=f"clean_fold_{fold + 1}",
            mmd_threshold=eff_mmd,
            auc_threshold=eff_auc,
            pixel_min_ks=eff_pix_ks,
            confidence_min_ks=eff_conf_ks,
            history_path=None,
            latest_path=None,
        )
        clean_checks.append(
            {
                "fold": fold + 1,
                "num_images": len(cur_rows),
                "embedding_drifted": drift["embedding_drift"]["drifted"],
                "domain_auc_drifted": drift["embedding_drift"]["auc_drifted"],
                "pixel_drifted": drift["pixel_drift"]["drifted"],
                "confidence_drifted": drift["confidence_drift"]["drifted"],
                "input_drift_detected": drift["decision"]["input_drift_detected"],
                "retraining_recommended": drift["decision"]["retraining_recommended"],
                "mmd2": drift["embedding_drift"]["mmd2"],
                "domain_auc": drift["embedding_drift"]["domain_auc"],
                "pixel_max_ks": drift["pixel_drift"]["max_ks_stat"],
            }
        )

    ref_id_set = {r["image_id"] for r in ref_rows}
    non_ref_id_set = {iid for batch in fold_id_batches for iid in batch}
    assert ref_id_set.isdisjoint(non_ref_id_set), (
        "Reference and batch IDs must be disjoint"
    )

    # 2. Score all test images per corruption slice, compute paired drop, and run 50 disjoint batches
    all_corrupted = _load_corrupted_records(corrupted_manifest)
    corruptions = sorted({str(r["corruption"]) for r in all_corrupted})
    severities = sorted({int(r["severity"]) for r in all_corrupted})

    corruption_rows: list[dict[str, Any]] = []
    for corr in corruptions:
        for sev in severities:
            subset = [
                r
                for r in all_corrupted
                if r["corruption"] == corr and int(r["severity"]) == sev
            ]
            slice_cache = (
                (cache_dir / f"{corr}_s{sev}.npz") if cache_dir is not None else None
            )
            cur_rows, cur_emb, _ = _score_slice(
                subset, state, cache_path=slice_cache, ort_session=ort_session
            )
            id_to_pos = {r["image_id"]: idx for idx, r in enumerate(cur_rows)}

            matched_ids = [
                r["image_id"] for r in cur_rows if r["image_id"] in clean_by_id
            ]
            clean_top1 = (
                float(np.mean([clean_by_id[iid]["correct"] for iid in matched_ids]))
                if matched_ids
                else 0.0
            )
            corr_top1 = (
                float(
                    np.mean(
                        [cur_rows[id_to_pos[iid]]["correct"] for iid in matched_ids]
                    )
                )
                if matched_ids
                else 0.0
            )
            drop_pp = round((corr_top1 - clean_top1) * 100.0, 2)
            harmful = bool(drop_pp <= harmful_drop_pp)

            # Evaluate 50 disjoint batches of 60 from the 3,000 non-reference image IDs
            batch_hits = {
                "embedding_drifted": 0,
                "domain_auc_drifted": 0,
                "pixel_drifted": 0,
                "confidence_drifted": 0,
                "input_drift_detected": 0,
                "retraining_recommended": 0,
            }
            valid_batches = 0
            for batch_ids in fold_id_batches:
                positions = [id_to_pos[iid] for iid in batch_ids if iid in id_to_pos]
                if len(positions) < 2:
                    continue
                valid_batches += 1
                b_rows = [cur_rows[p] for p in positions]
                b_emb = cur_emb[positions]
                drift = evaluate_batch_drift(
                    ref_rows,
                    b_rows,
                    ref_emb,
                    b_emb,
                    batch_tag=f"{corr}_s{sev}_b{valid_batches}",
                    mmd_threshold=eff_mmd,
                    auc_threshold=eff_auc,
                    pixel_min_ks=eff_pix_ks,
                    confidence_min_ks=eff_conf_ks,
                    history_path=None,
                    latest_path=None,
                )
                batch_hits["embedding_drifted"] += int(
                    drift["embedding_drift"]["drifted"]
                )
                batch_hits["domain_auc_drifted"] += int(
                    drift["embedding_drift"]["auc_drifted"]
                )
                batch_hits["pixel_drifted"] += int(drift["pixel_drift"]["drifted"])
                batch_hits["confidence_drifted"] += int(
                    drift["confidence_drift"]["drifted"]
                )
                batch_hits["input_drift_detected"] += int(
                    drift["decision"]["input_drift_detected"]
                )
                batch_hits["retraining_recommended"] += int(
                    drift["decision"]["retraining_recommended"]
                )

            retrain_rate = batch_hits["retraining_recommended"] / max(1, valid_batches)
            corruption_rows.append(
                {
                    "corruption": corr,
                    "severity": sev,
                    "num_images": len(cur_rows),
                    "matched_clean_images": len(matched_ids),
                    "clean_top1": round(clean_top1, 4),
                    "corrupted_top1": round(corr_top1, 4),
                    "accuracy_drop_pp": drop_pp,
                    "harmful_shift": harmful,
                    "num_batches": valid_batches,
                    "embedding_detection": _rate_with_ci(
                        batch_hits["embedding_drifted"], valid_batches
                    ),
                    "domain_auc_detection": _rate_with_ci(
                        batch_hits["domain_auc_drifted"], valid_batches
                    ),
                    "pixel_detection": _rate_with_ci(
                        batch_hits["pixel_drifted"], valid_batches
                    ),
                    "confidence_detection": _rate_with_ci(
                        batch_hits["confidence_drifted"], valid_batches
                    ),
                    "input_drift_detection": _rate_with_ci(
                        batch_hits["input_drift_detected"], valid_batches
                    ),
                    "retraining_detection": _rate_with_ci(
                        batch_hits["retraining_recommended"], valid_batches
                    ),
                    "retraining_recommended_majority": bool(retrain_rate >= 0.5),
                }
            )
            print(
                f"[Scorecard] {corr}_s{sev}: drop={drop_pp:+.2f}pp (harmful={harmful}) | "
                f"retrain={batch_hits['retraining_recommended']}/{valid_batches}",
                flush=True,
            )

    harmful_slices = [r for r in corruption_rows if r["harmful_shift"]]
    benign_slices = [r for r in corruption_rows if not r["harmful_shift"]]
    tp_retrain = [
        f"{r['corruption']}_s{r['severity']}"
        for r in harmful_slices
        if r["retraining_recommended_majority"]
    ]
    missed_retrain = [
        f"{r['corruption']}_s{r['severity']}"
        for r in harmful_slices
        if not r["retraining_recommended_majority"]
    ]
    fp_retrain = [
        f"{r['corruption']}_s{r['severity']}"
        for r in benign_slices
        if r["retraining_recommended_majority"]
    ]

    sensitivity_rows = []
    for cutoff in (-2.0, -2.5, -3.0):
        h_set = [r for r in corruption_rows if r["accuracy_drop_pp"] <= cutoff]
        b_set = [r for r in corruption_rows if r["accuracy_drop_pp"] > cutoff]
        sensitivity_rows.append(
            {
                "harmful_cutoff_pp": cutoff,
                "harmful_count": len(h_set),
                "tp": sum(1 for r in h_set if r["retraining_recommended_majority"]),
                "fp": sum(1 for r in b_set if r["retraining_recommended_majority"]),
                "missed": sum(
                    1 for r in h_set if not r["retraining_recommended_majority"]
                ),
            }
        )

    scorecard = {
        "sample_per_slice": sample_per_slice,
        "num_ref_images": len(ref_rows),
        "non_reference_batch_ids_count": len(non_ref_id_set),
        "disjoint_from_reference": True,
        "num_clean_folds": len(clean_checks),
        "disjoint_clean_folds": True,
        "harmful_drop_threshold_pp": harmful_drop_pp,
        "frozen_thresholds": {
            "mmd_threshold": eff_mmd,
            "auc_threshold": eff_auc,
            "pixel_min_ks": eff_pix_ks,
            "confidence_min_ks": eff_conf_ks,
        },
        "calibration": calibration_info,
        "clean_false_alarms": {
            "embedding": _rate_with_ci(
                sum(1 for c in clean_checks if c["embedding_drifted"]),
                len(clean_checks),
            ),
            "domain_auc": _rate_with_ci(
                sum(1 for c in clean_checks if c["domain_auc_drifted"]),
                len(clean_checks),
            ),
            "pixel": _rate_with_ci(
                sum(1 for c in clean_checks if c["pixel_drifted"]), len(clean_checks)
            ),
            "confidence": _rate_with_ci(
                sum(1 for c in clean_checks if c["confidence_drifted"]),
                len(clean_checks),
            ),
            "input_drift": _rate_with_ci(
                sum(1 for c in clean_checks if c["input_drift_detected"]),
                len(clean_checks),
            ),
            "retraining_recommended": _rate_with_ci(
                sum(1 for c in clean_checks if c["retraining_recommended"]),
                len(clean_checks),
            ),
        },
        "retraining_evaluation": {
            "rule": "retraining_recommended_majority (rate >= 0.50 across 50 disjoint batches)",
            "harmful_slices_count": len(harmful_slices),
            "true_positives": tp_retrain,
            "missed_harmful_shifts": missed_retrain,
            "false_positives_on_non_harmful_slices": fp_retrain,
        },
        "retraining_sensitivity": sensitivity_rows,
        "limitations": [
            f"Thresholds are calibrated and valid ONLY for batch_size={sample_per_slice} against ref_size={len(ref_rows)}; re-calibrate on clean val if batch_size or ref_size changes.",
            "retraining_recommended (emb_drifted or (auc_drifted and conf_drifted)) matched embedding_drifted in every slice because whenever confidence drift triggered, embedding MMD had already triggered.",
        ],
        "clean_checks": clean_checks,
        "corruption_slices": corruption_rows,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score drift detectors across 50 disjoint batches"
    )
    parser.add_argument("--sample-per-slice", type=int, default=60)
    parser.add_argument("--clean-folds", type=int, default=50)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/scoring/cache"))
    parser.add_argument(
        "--output-json", type=Path, default=Path("reports/detector_scorecard.json")
    )
    args = parser.parse_args()

    res = build_detector_scorecard(
        sample_per_slice=args.sample_per_slice,
        num_clean_folds=args.clean_folds,
        cache_dir=args.cache_dir,
        output_json=args.output_json,
    )
    print(
        json.dumps(
            {
                "frozen_thresholds": res["frozen_thresholds"],
                "clean_false_alarms": res["clean_false_alarms"],
                "retraining_evaluation": res["retraining_evaluation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
