"""
Attach the small serving artifacts to an existing training run, so the
model version registered from that run is self-contained.

Logs onto the run:
    params   : temperature, abstention_threshold, target_selective_accuracy
    metrics  : ece_before_calibration, ece_after_calibration, coverage,
               selective_accuracy
    artifacts: serving/calibration.json, serving/label_map.json,
               serving/breed_to_species.json

Reads the calibration results that calibrate.py already saved — it does NOT
re-run the model — and refuses to attach them to a run whose backbone or
accuracy doesn't match (see helpers/serving_artifacts.py). Nothing large is
written: the model weights are never touched or duplicated.

Safe to re-run: if the run already has serving/calibration.json, it does
nothing.

Run:
    uv run attach-artifacts \
        --run-id 134389cac7e04fb88496b7a5c1bb5436 \
        --checkpoint-dir models/candidate_masked-gnu-592
"""

import argparse
import json
from pathlib import Path

from mlflow import MlflowClient

from pet_breed_classification import config
from pet_breed_classification.inference.artifacts import (
    build_breed_to_species,
    calibration_to_params_and_metrics,
    check_calibration_matches_run,
)


def read_json(path: Path):
    with path.open() as f:
        return json.load(f)


def already_attached(client: MlflowClient, run_id: str) -> bool:
    existing = [info.path for info in client.list_artifacts(run_id, config.SERVING_ARTIFACT_DIR)]
    return config.SERVING_CALIBRATION_FILE in existing


def attach_serving_artifacts(
    client: MlflowClient,
    run_id: str,
    calibration: dict,
    label_map: dict[str, int],
    breed_to_species: dict[str, str],
) -> bool:
    """Log the serving params/metrics/artifacts onto `run_id`.

    Returns False (and logs nothing) if they were already attached. Raises
    ValueError, before logging anything, if the calibration doesn't match
    the run.
    """
    if already_attached(client, run_id):
        return False

    run = client.get_run(run_id)
    check_calibration_matches_run(
        run.data.params, run.data.metrics, calibration, config.CALIBRATION_MATCH_TOLERANCE
    )

    params, metrics = calibration_to_params_and_metrics(calibration)
    for key, value in params.items():
        client.log_param(run_id, key, value)
    for key, value in metrics.items():
        client.log_metric(run_id, key, value)

    client.log_dict(run_id, label_map, config.SERVING_LABEL_MAP_FILE)
    client.log_dict(run_id, breed_to_species, config.SERVING_BREED_TO_SPECIES_FILE)
    # Logged last on purpose: already_attached() treats this file as the
    # marker that everything above was written.
    client.log_dict(run_id, calibration, config.SERVING_CALIBRATION_FILE)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run-id", required=True, help="MLflow run ID of the winning training run.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Directory holding the calibration results for that run's checkpoint.",
    )
    args = parser.parse_args()

    # Same naming rule calibrate.py uses to save its results next to the checkpoint.
    calibration_path = args.checkpoint_dir / config.CALIBRATION_RESULTS_PATH.name
    calibration = read_json(calibration_path)
    label_map = read_json(config.LABEL_MAP_PATH)
    breed_to_species = build_breed_to_species(read_json(config.MANIFEST_PATH), label_map)

    client = MlflowClient()
    attached = attach_serving_artifacts(client, args.run_id, calibration, label_map, breed_to_species)

    if not attached:
        print(f"Run {args.run_id} already has {config.SERVING_CALIBRATION_FILE}; nothing to do.")
        return

    print(f"Attached serving artifacts to run {args.run_id}:")
    print(f"  calibration source : {calibration_path}")
    print(f"  temperature        : {calibration['temperature']:.4f}")
    print(f"  threshold          : {calibration['threshold']:.4f}")
    print(f"  coverage           : {calibration['coverage']:.4f}")
    print(f"  selective_accuracy : {calibration['selective_accuracy']:.4f}")
    print(f"  artifacts          : {config.SERVING_ARTIFACT_DIR}/ (3 small JSON files)")


if __name__ == "__main__":
    main()