"""Reproducible batch scoring CLI outputting predictions, pixel stats, and embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pet_breed_classification import config
from pet_breed_classification.api.dependencies import load_api_state
from pet_breed_classification.data import transforms as features
from pet_breed_classification.data.manifest import load_split_records
from pet_breed_classification.monitoring.drift import (
    compute_pixel_stats,
    evaluate_batch_drift,
)


def _load_corrupted_records(
    manifest_path: Path,
    corruption: str | None = None,
    severity: int | None = None,
) -> list[dict[str, Any]]:
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    if corruption is not None:
        records = [r for r in records if r.get("corruption") == corruption]
    if severity is not None:
        records = [r for r in records if int(r.get("severity", -1)) == severity]
    return records


def _extract_logits_and_embeddings(
    model: Any,
    batch_tensor: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Run forward pass returning (logits, penultimate_embeddings)."""
    captured: list[torch.Tensor] = []
    hook_handle = None
    if hasattr(model, "avgpool") and isinstance(model, torch.nn.Module):

        def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
            captured.append(out.flatten(1).detach().cpu())

        hook_handle = model.avgpool.register_forward_hook(_hook)

    try:
        with torch.no_grad():
            logits = model(batch_tensor).detach().cpu().numpy()
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    embeddings = captured[0].numpy() if captured else logits.copy()
    return logits, embeddings


def run_batch_scoring(
    split: str = "test",
    num_images: int = 1000,
    batch_size: int = 32,
    tag: str = "clean_ref",
    output_dir: Path = Path("data/scoring/output"),
    corrupted_manifest: Path | None = None,
    corruption: str | None = None,
    severity: int | None = None,
    ref_tag: str | None = None,
    backbone_name: str = "resnet50",
    history_path: Path | None = Path("reports/drift_history.jsonl"),
    latest_path: Path | None = Path("reports/latest_drift.json"),
) -> dict[str, Any]:
    """Score a deterministic sample of images and write scores, embeddings, and summary."""
    state = load_api_state(backbone_name=backbone_name)
    model = state["model"]
    device = state["device"]
    transform = state["transform"]
    index_to_breed = state["index_to_breed"]
    temperature = float(state["temperature"])
    threshold = float(state["threshold"])

    if corrupted_manifest is not None:
        records = _load_corrupted_records(
            corrupted_manifest, corruption=corruption, severity=severity
        )
    else:
        records = load_split_records(split)

    rng = np.random.default_rng(config.SPLIT_SEED)
    if len(records) > num_images:
        chosen = rng.choice(len(records), size=num_images, replace=False)
        records = [records[int(i)] for i in sorted(chosen)]

    output_dir.mkdir(parents=True, exist_ok=True)
    scored_rows: list[dict[str, Any]] = []
    all_embeddings: list[np.ndarray] = []
    correct = 0

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        imgs = [features.load_image(Path(r["path"])) for r in chunk]
        pixel_list = [compute_pixel_stats(img) for img in imgs]
        batch_tensor = torch.stack([transform(img) for img in imgs]).to(device)

        logits_np, emb_np = _extract_logits_and_embeddings(model, batch_tensor)
        all_embeddings.append(emb_np.astype(np.float32))

        scaled = torch.from_numpy(logits_np) / temperature
        probs = torch.softmax(scaled, dim=1).numpy()

        for idx, rec in enumerate(chunk):
            prob_row = probs[idx]
            pred_idx = int(np.argmax(prob_row))
            conf = float(prob_row[pred_idx])
            decision = "accepted" if conf >= threshold else "uncertain"
            true_idx = int(rec["class_index"])
            correct += int(pred_idx == true_idx)
            scored_rows.append(
                {
                    "image_id": rec.get("image_id", Path(rec["path"]).stem),
                    "path": rec["path"],
                    "true_class": true_idx,
                    "pred_class": pred_idx,
                    "pred_breed": index_to_breed.get(pred_idx, str(pred_idx)),
                    "confidence": round(conf, 6),
                    "decision": decision,
                    "pixel_stats": pixel_list[idx],
                }
            )

    embeddings_arr = (
        np.vstack(all_embeddings)
        if all_embeddings
        else np.empty((0, config.NUM_CLASSES), dtype=np.float32)
    )

    scores_path = output_dir / f"scores_{tag}.jsonl"
    with scores_path.open("w", encoding="utf-8") as f:
        for row in scored_rows:
            f.write(json.dumps(row) + "\n")

    emb_path = output_dir / f"embeddings_{tag}.npy"
    np.save(emb_path, embeddings_arr)

    summary = {
        "tag": tag,
        "num_images": len(scored_rows),
        "accuracy": round(correct / max(1, len(scored_rows)), 4),
        "abstention_rate": round(
            sum(1 for r in scored_rows if r["decision"] == "uncertain")
            / max(1, len(scored_rows)),
            4,
        ),
        "mean_confidence": round(
            float(np.mean([r["confidence"] for r in scored_rows]))
            if scored_rows
            else 0.0,
            4,
        ),
        "model_source": state["source"],
        "scores_path": str(scores_path),
        "embeddings_path": str(emb_path),
    }

    if ref_tag is not None and (output_dir / f"scores_{ref_tag}.jsonl").exists():
        ref_records = [
            json.loads(line)
            for line in (output_dir / f"scores_{ref_tag}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        ref_emb = np.load(output_dir / f"embeddings_{ref_tag}.npy")
        summary["drift_check"] = evaluate_batch_drift(
            ref_records=ref_records,
            cur_records=scored_rows,
            ref_embeddings=ref_emb,
            cur_embeddings=embeddings_arr,
            batch_tag=tag,
            history_path=history_path,
            latest_path=latest_path,
        )

    summary_path = output_dir / f"summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-score images to data/scoring/output/"
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-images", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tag", default="clean_ref")
    parser.add_argument("--output-dir", type=Path, default=Path("data/scoring/output"))
    parser.add_argument("--corrupted-manifest", type=Path, default=None)
    parser.add_argument("--corruption", default=None)
    parser.add_argument("--severity", type=int, default=None)
    parser.add_argument(
        "--ref-tag",
        default=None,
        help="If set, trigger drift check against this reference tag",
    )
    args = parser.parse_args()

    res = run_batch_scoring(
        split=args.split,
        num_images=args.num_images,
        batch_size=args.batch_size,
        tag=args.tag,
        output_dir=args.output_dir,
        corrupted_manifest=args.corrupted_manifest,
        corruption=args.corruption,
        severity=args.severity,
        ref_tag=args.ref_tag,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
