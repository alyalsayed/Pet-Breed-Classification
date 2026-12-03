"""Embedding, pixel-statistics, and confidence-distribution drift detectors."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from pet_breed_classification import config


def compute_pixel_stats(img: Image.Image) -> dict[str, float]:
    """Compute cheap pixel statistics (brightness, contrast, sharpness) on an RGB image."""
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    brightness = float(gray.mean())
    contrast = float(gray.std())
    # 4-neighbor discrete Laplacian variance for sharpness (no OpenCV dependency)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        sharpness = 0.0
    else:
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        sharpness = float(lap.var())
    return {
        "brightness": round(brightness, 6),
        "contrast": round(contrast, 6),
        "sharpness": round(sharpness, 6),
    }


def compute_mmd_rbf(ref: np.ndarray, cur: np.ndarray, max_samples: int = 500) -> float:
    """Compute unbiased RBF-kernel Maximum Mean Discrepancy (MMD^2) between two 2D arrays."""
    rng = np.random.default_rng(config.SPLIT_SEED)
    if len(ref) > max_samples:
        ref = ref[rng.choice(len(ref), size=max_samples, replace=False)]
    if len(cur) > max_samples:
        cur = cur[rng.choice(len(cur), size=max_samples, replace=False)]

    x = np.asarray(ref, dtype=np.float64)
    y = np.asarray(cur, dtype=np.float64)
    if len(x) < 2 or len(y) < 2:
        return 0.0

    # Median heuristic for RBF gamma
    pooled = np.vstack([x[: min(len(x), 150)], y[: min(len(y), 150)]])
    dists = np.sum((pooled[:, None, :] - pooled[None, :, :]) ** 2, axis=-1)
    med = float(np.median(dists[dists > 0])) if np.any(dists > 0) else 1.0
    gamma = 1.0 / max(med, 1e-8)

    def _rbf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sq = (
            np.sum(a**2, axis=1, keepdims=True) + np.sum(b**2, axis=1) - 2.0 * (a @ b.T)
        )
        return np.exp(-gamma * np.maximum(sq, 0.0))

    k_xx = _rbf(x, x)
    k_yy = _rbf(y, y)
    k_xy = _rbf(x, y)

    n, m = len(x), len(y)
    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)
    mmd2 = (
        (k_xx.sum() / (n * (n - 1)))
        + (k_yy.sum() / (m * (m - 1)))
        - (2.0 * k_xy.mean())
    )
    return float(max(0.0, mmd2))


def compute_domain_classifier_auc(ref: np.ndarray, cur: np.ndarray) -> float:
    """Estimate separability between reference and current embeddings via 3-fold ROC-AUC."""
    n = min(len(ref), len(cur), 500)
    if n < 6:
        return 0.5
    rng = np.random.default_rng(config.SPLIT_SEED)
    ref_s = ref[rng.choice(len(ref), size=n, replace=False)] if len(ref) > n else ref
    cur_s = cur[rng.choice(len(cur), size=n, replace=False)] if len(cur) > n else cur

    x = np.vstack([ref_s, cur_s])
    y = np.concatenate(
        [np.zeros(len(ref_s), dtype=int), np.ones(len(cur_s), dtype=int)]
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.SPLIT_SEED)
    preds = np.zeros(len(y), dtype=np.float64)
    for train_idx, val_idx in cv.split(x, y):
        clf = LogisticRegression(max_iter=300, C=1.0, random_state=config.SPLIT_SEED)
        clf.fit(x[train_idx], y[train_idx])
        preds[val_idx] = clf.predict_proba(x[val_idx])[:, 1]
    return round(float(roc_auc_score(y, preds)), 4)


def wilson_ci_95(successes: int, total: int) -> list[float]:
    """Compute the 95% Wilson score confidence interval [low, high] for a proportion."""
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p_hat = successes / total
    denom = 1.0 + (z**2) / total
    center = (p_hat + (z**2) / (2.0 * total)) / denom
    half_width = (
        z * np.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * total)) / total) / denom
    )
    return [
        round(float(max(0.0, center - half_width)), 4),
        round(float(min(1.0, center + half_width)), 4),
    ]


def calibrate_drift_thresholds(
    val_records: list[dict[str, Any]],
    val_embeddings: np.ndarray,
    batch_size: int = 60,
    num_pairs: int = 120,
    auc_pairs: int = 40,
    quantile: float = 0.99,
) -> dict[str, Any]:
    """Calibrate MMD^2, domain AUC, pixel KS, and confidence KS thresholds on clean val only.

    Uses empirical null quantiles from clean validation sub-batch pairs without fixed
    arbitrary margins, keeping test and corrupted slices strictly unseen during calibration.
    """
    n = len(val_embeddings)
    if n < 8:
        return {
            "mmd_threshold": 0.02,
            "auc_threshold": 0.75,
            "pixel_min_ks": 0.15,
            "confidence_min_ks": 0.15,
            "val_sample_count": n,
            "num_pairs": 0,
            "auc_pairs": 0,
            "batch_size": batch_size,
            "quantile": quantile,
        }

    eff_batch = min(batch_size, n // 2)
    rng = np.random.default_rng(config.SPLIT_SEED)
    mmd_vals: list[float] = []
    auc_vals: list[float] = []
    pix_ks_vals: list[float] = []
    conf_ks_vals: list[float] = []

    for idx in range(num_pairs):
        perm = rng.permutation(n)
        idx_a = perm[:eff_batch]
        idx_b = perm[eff_batch : 2 * eff_batch]

        emb_a = val_embeddings[idx_a]
        emb_b = val_embeddings[idx_b]
        mmd_vals.append(compute_mmd_rbf(emb_a, emb_b, max_samples=eff_batch))
        if idx < auc_pairs:
            auc_vals.append(compute_domain_classifier_auc(emb_a, emb_b))

        rec_a = [val_records[int(i)] for i in idx_a]
        rec_b = [val_records[int(i)] for i in idx_b]
        pix_ks_vals.append(
            detect_pixel_drift(
                [r["pixel_stats"] for r in rec_a],
                [r["pixel_stats"] for r in rec_b],
                min_ks=0.0,
            )["max_ks_stat"]
        )
        conf_ks_vals.append(
            detect_confidence_drift(
                np.array([r["confidence"] for r in rec_a], dtype=np.float64),
                np.array([r["confidence"] for r in rec_b], dtype=np.float64),
                min_ks=0.0,
            )["ks_stat"]
        )

    return {
        "mmd_threshold": round(float(np.quantile(mmd_vals, quantile)), 6),
        "auc_threshold": round(float(np.quantile(auc_vals, quantile)), 4),
        "pixel_min_ks": round(float(np.quantile(pix_ks_vals, quantile)), 4),
        "confidence_min_ks": round(float(np.quantile(conf_ks_vals, quantile)), 4),
        "val_sample_count": n,
        "num_pairs": num_pairs,
        "auc_pairs": min(num_pairs, auc_pairs),
        "batch_size": eff_batch,
        "quantile": quantile,
    }


def detect_pixel_drift(
    ref_stats: list[dict[str, float]],
    cur_stats: list[dict[str, float]],
    p_threshold: float = 0.01,
    min_ks: float = 0.15,
) -> dict[str, Any]:
    """Detect input drift on 3 pixel features using Bonferroni-corrected KS + min effect size."""
    features_out: dict[str, Any] = {}
    corrected_p = p_threshold / 3.0
    max_ks = 0.0
    drifted = False
    for feat in ("brightness", "contrast", "sharpness"):
        r = np.array([row[feat] for row in ref_stats], dtype=np.float64)
        c = np.array([row[feat] for row in cur_stats], dtype=np.float64)
        res = ks_2samp(r, c)
        ks_stat = float(res.statistic)
        p_val = float(res.pvalue)
        feat_drifted = bool(p_val < corrected_p and ks_stat >= min_ks)
        max_ks = max(max_ks, ks_stat)
        drifted = drifted or feat_drifted
        features_out[feat] = {
            "ks_stat": round(ks_stat, 4),
            "p_value": round(p_val, 6),
            "ref_mean": round(float(r.mean()), 4),
            "cur_mean": round(float(c.mean()), 4),
            "drifted": feat_drifted,
        }
    return {
        "max_ks_stat": round(max_ks, 4),
        "corrected_p_threshold": round(corrected_p, 6),
        "min_ks": min_ks,
        "drifted": drifted,
        "features": features_out,
    }


def detect_confidence_drift(
    ref_conf: np.ndarray,
    cur_conf: np.ndarray,
    ref_abstain: np.ndarray | None = None,
    cur_abstain: np.ndarray | None = None,
    p_threshold: float = 0.01,
    min_ks: float = 0.15,
) -> dict[str, Any]:
    """Track calibrated confidence-distribution drift with KS significance + min effect size."""
    res = ks_2samp(ref_conf, cur_conf)
    ks_stat = float(res.statistic)
    p_val = float(res.pvalue)
    ref_abs_rate = float(np.mean(ref_abstain)) if ref_abstain is not None else 0.0
    cur_abs_rate = float(np.mean(cur_abstain)) if cur_abstain is not None else 0.0
    return {
        "ks_stat": round(ks_stat, 4),
        "p_value": round(p_val, 6),
        "min_ks": min_ks,
        "ref_mean_confidence": round(float(np.mean(ref_conf)), 4),
        "cur_mean_confidence": round(float(np.mean(cur_conf)), 4),
        "ref_abstention_rate": round(ref_abs_rate, 4),
        "cur_abstention_rate": round(cur_abs_rate, 4),
        "drifted": bool(p_val < p_threshold and ks_stat >= min_ks),
    }


def evaluate_batch_drift(
    ref_records: list[dict[str, Any]],
    cur_records: list[dict[str, Any]],
    ref_embeddings: np.ndarray,
    cur_embeddings: np.ndarray,
    batch_tag: str = "latest",
    mmd_threshold: float = 0.02,
    auc_threshold: float = 0.75,
    pixel_min_ks: float = 0.15,
    confidence_min_ks: float = 0.15,
    history_path: Path | None = Path("reports/drift_history.jsonl"),
    latest_path: Path | None = Path("reports/latest_drift.json"),
) -> dict[str, Any]:
    """Run embedding, pixel-statistics, and confidence drift checks with overall decisions.

    Note: Frozen validation-calibrated thresholds (0.00989 MMD^2, 0.5913 AUC, 0.2801 pixel KS,
    0.2968 confidence KS) are valid only for batch_size=60 against the current reference size
    (ref_size=669); re-calibrate on clean val if batch_size or ref_size changes.
    """
    mmd2 = compute_mmd_rbf(ref_embeddings, cur_embeddings)
    domain_auc = compute_domain_classifier_auc(ref_embeddings, cur_embeddings)
    pixel_res = detect_pixel_drift(
        [r["pixel_stats"] for r in ref_records],
        [r["pixel_stats"] for r in cur_records],
        min_ks=pixel_min_ks,
    )
    conf_res = detect_confidence_drift(
        np.array([r["confidence"] for r in ref_records], dtype=np.float64),
        np.array([r["confidence"] for r in cur_records], dtype=np.float64),
        np.array([r["decision"] == "uncertain" for r in ref_records], dtype=np.float64),
        np.array([r["decision"] == "uncertain" for r in cur_records], dtype=np.float64),
        min_ks=confidence_min_ks,
    )

    emb_drifted = bool(mmd2 >= mmd_threshold)
    auc_drifted = bool(domain_auc >= auc_threshold)
    pix_drifted = bool(pixel_res["drifted"])
    conf_drifted = bool(conf_res["drifted"])

    input_drift_detected = emb_drifted or auc_drifted or pix_drifted
    retraining_recommended = emb_drifted or (auc_drifted and conf_drifted)

    result: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "batch_tag": batch_tag,
        "num_ref": len(ref_records),
        "num_cur": len(cur_records),
        "decision": {
            "input_drift_detected": input_drift_detected,
            "retraining_recommended": retraining_recommended,
            "mmd_threshold": mmd_threshold,
            "auc_threshold": auc_threshold,
        },
        "embedding_drift": {
            "mmd2": round(mmd2, 6),
            "domain_auc": domain_auc,
            "threshold": mmd_threshold,
            "auc_threshold": auc_threshold,
            "drifted": emb_drifted,
            "auc_drifted": auc_drifted,
        },
        "pixel_drift": pixel_res,
        "confidence_drift": conf_res,
    }

    if history_path is not None:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
    if latest_path is not None:
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _load_scored_batch(
    batch_dir: Path, tag: str
) -> tuple[list[dict[str, Any]], np.ndarray]:
    records_path = batch_dir / f"scores_{tag}.jsonl"
    emb_path = batch_dir / f"embeddings_{tag}.npy"
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    embeddings = np.load(emb_path)
    return records, embeddings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run embedding, pixel, and confidence drift checks"
    )
    parser.add_argument("--scoring-dir", type=Path, default=Path("data/scoring/output"))
    parser.add_argument("--ref-tag", default="clean_ref")
    parser.add_argument("--cur-tag", default="current")
    parser.add_argument("--mmd-threshold", type=float, default=0.02)
    args = parser.parse_args()

    ref_records, ref_emb = _load_scored_batch(args.scoring_dir, args.ref_tag)
    cur_records, cur_emb = _load_scored_batch(args.scoring_dir, args.cur_tag)
    res = evaluate_batch_drift(
        ref_records=ref_records,
        cur_records=cur_records,
        ref_embeddings=ref_emb,
        cur_embeddings=cur_emb,
        batch_tag=args.cur_tag,
        mmd_threshold=args.mmd_threshold,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
