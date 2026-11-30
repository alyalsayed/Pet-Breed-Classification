"""CI quality gate checking that model top-1 accuracy meets the baseline threshold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pet_breed_classification import config

DEFAULT_MIN_TOP1_BASELINE = 0.90


def evaluate_quality_gate(
    calibration_path: Path = config.CALIBRATION_RESULTS_PATH,
    min_top1: float = DEFAULT_MIN_TOP1_BASELINE,
) -> tuple[bool, float, str]:
    """Verify recorded top-1 accuracy meets or exceeds ``min_top1``.

    Returns (passed, observed_top1, message).
    """
    if not calibration_path.exists():
        return False, 0.0, f"Quality gate failed: calibration/eval file not found at {calibration_path}"

    with calibration_path.open() as f:
        data = json.load(f)

    top1 = data.get("overall_accuracy")
    if top1 is None:
        return False, 0.0, f"Quality gate failed: 'overall_accuracy' missing in {calibration_path}"

    top1 = float(top1)
    if top1 < min_top1:
        return (
            False,
            top1,
            f"Quality gate FAILED: top-1 accuracy {top1:.4f} is below baseline {min_top1:.4f}",
        )

    return (
        True,
        top1,
        f"Quality gate PASSED: top-1 accuracy {top1:.4f} >= baseline {min_top1:.4f}",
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
    args = parser.parse_args()

    passed, _, message = evaluate_quality_gate(
        calibration_path=args.calibration_path,
        min_top1=args.min_top1,
    )
    print(message)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
