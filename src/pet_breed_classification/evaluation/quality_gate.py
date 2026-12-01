"""CI quality gate checking ONNX model validity and top-1 accuracy baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from pet_breed_classification import config

DEFAULT_MIN_TOP1_BASELINE = 0.90


def _validate_onnx_model(onnx_path: Path) -> tuple[bool, str]:
    """Verify ONNX file exists, passes onnx.checker, and runs finite CPU inference."""
    if not onnx_path.exists() or onnx_path.stat().st_size == 0:
        return (
            False,
            f"Quality gate failed: ONNX model not found or empty at {onnx_path}",
        )

    try:
        import onnx
        import onnxruntime as ort

        onnx.checker.check_model(onnx.load(str(onnx_path)))
        session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        input_name = session.get_inputs()[0].name
        dummy = np.zeros((1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32)
        out = session.run(None, {input_name: dummy})[0]
        if out.shape != (1, config.NUM_CLASSES):
            return False, (
                f"Quality gate failed: ONNX output shape {out.shape} != (1, {config.NUM_CLASSES})"
            )
        if not bool(np.isfinite(out).all()):
            return False, "Quality gate failed: ONNX output contains non-finite values"
    except Exception as exc:
        return (
            False,
            f"Quality gate failed: ONNX validation error for {onnx_path}: {exc}",
        )

    return True, f"ONNX model {onnx_path} verified ({out.shape})"


def evaluate_quality_gate(
    calibration_path: Path = config.CALIBRATION_RESULTS_PATH,
    min_top1: float = DEFAULT_MIN_TOP1_BASELINE,
    onnx_path: Path | None = None,
) -> tuple[bool, float, str]:
    """Verify optional ONNX model validity and that top-1 accuracy meets ``min_top1``.

    Returns (passed, observed_top1, message).
    """
    if onnx_path is not None:
        ok, onnx_msg = _validate_onnx_model(onnx_path)
        if not ok:
            return False, 0.0, onnx_msg

    if not calibration_path.exists():
        return (
            False,
            0.0,
            f"Quality gate failed: calibration/eval file not found at {calibration_path}",
        )

    with calibration_path.open() as f:
        data = json.load(f)

    top1 = data.get("overall_accuracy")
    if top1 is None:
        return (
            False,
            0.0,
            f"Quality gate failed: 'overall_accuracy' missing in {calibration_path}",
        )

    top1 = float(top1)
    if top1 < min_top1:
        return (
            False,
            top1,
            f"Quality gate FAILED: top-1 accuracy {top1:.4f} is below baseline {min_top1:.4f}",
        )

    suffix = f" [ONNX verified: {onnx_path}]" if onnx_path is not None else ""
    return (
        True,
        top1,
        f"Quality gate PASSED: top-1 accuracy {top1:.4f} >= baseline {min_top1:.4f}{suffix}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration-path",
        type=Path,
        default=config.CALIBRATION_RESULTS_PATH,
        help="Path to calibration/evaluation JSON containing overall_accuracy",
    )
    parser.add_argument(
        "--min-top1",
        type=float,
        default=DEFAULT_MIN_TOP1_BASELINE,
        help="Minimum required top-1 accuracy baseline",
    )
    parser.add_argument(
        "--onnx-path",
        type=Path,
        default=None,
        help="Optional ONNX model path to validate with onnx.checker and ORT CPU inference",
    )
    args = parser.parse_args()

    passed, _, message = evaluate_quality_gate(
        calibration_path=args.calibration_path,
        min_top1=args.min_top1,
        onnx_path=args.onnx_path,
    )
    print(message)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
