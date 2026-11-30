"""
Tests for attaching serving artifacts to a training run.

The first half tests the pure logic in helpers/serving_artifacts.py. The
second half runs attach_serving_artifacts() against a throwaway MLflow store
in a temp directory — it never touches the project's real mlruns/ folder.

Run:
    uv run pytest tests/test_serving_artifacts.py -v
"""

import mlflow
import pytest
from mlflow import MlflowClient

from pet_breed_classification import config
from pet_breed_classification.inference.artifacts import (
    build_breed_to_species,
    calibration_to_params_and_metrics,
    check_calibration_matches_run,
)
from pet_breed_classification.registry.artifacts import attach_serving_artifacts

# Mirrors the real validated results for the winning ResNet-50 run.
RUN_BEST_VAL_TOP1 = 0.9473684210526315
CALIBRATION = {
    "backbone": "resnet50",
    "temperature": 0.7726,
    "ece_before": 0.0547,
    "ece_after": 0.0369,
    "target_selective_accuracy": 0.95,
    "threshold": 0.3481,
    "coverage": 0.9927,
    "selective_accuracy": 0.9506,
    "overall_accuracy": 0.9474,
    "top_confused_pairs": [["Ragdoll", "Birman", 3]],
}
LABEL_MAP = {"Abyssinian": 0, "Bengal": 1, "beagle": 2}
MANIFEST_RECORDS = [
    {"breed": "Abyssinian", "species": "cat"},
    {"breed": "Abyssinian", "species": "cat"},
    {"breed": "Bengal", "species": "cat"},
    {"breed": "beagle", "species": "dog"},
]


# ---------------------------------------------------------------------------
# build_breed_to_species
# ---------------------------------------------------------------------------

def test_build_breed_to_species_maps_each_breed_once():
    result = build_breed_to_species(MANIFEST_RECORDS, LABEL_MAP)
    assert result == {"Abyssinian": "cat", "Bengal": "cat", "beagle": "dog"}


def test_build_breed_to_species_rejects_conflicting_species():
    records = MANIFEST_RECORDS + [{"breed": "Bengal", "species": "dog"}]
    with pytest.raises(ValueError, match="more than one species"):
        build_breed_to_species(records, LABEL_MAP)


def test_build_breed_to_species_rejects_breeds_missing_from_label_map():
    label_map_missing_a_breed = {"Abyssinian": 0, "Bengal": 1}
    with pytest.raises(ValueError, match="differ"):
        build_breed_to_species(MANIFEST_RECORDS, label_map_missing_a_breed)


# ---------------------------------------------------------------------------
# check_calibration_matches_run
# ---------------------------------------------------------------------------

def test_matching_calibration_passes():
    check_calibration_matches_run(
        {"backbone": "resnet50"},
        {"best_val_top1": RUN_BEST_VAL_TOP1},
        CALIBRATION,
        config.CALIBRATION_MATCH_TOLERANCE,
    )


def test_backbone_mismatch_is_rejected():
    with pytest.raises(ValueError, match="Backbone mismatch"):
        check_calibration_matches_run(
            {"backbone": "resnet18"},
            {"best_val_top1": RUN_BEST_VAL_TOP1},
            CALIBRATION,
            config.CALIBRATION_MATCH_TOLERANCE,
        )


def test_other_resnet50_run_is_rejected():
    """The project's two ResNet-50 runs scored 0.9456 and 0.9474 — a single
    validation image apart. Calibration for one must not attach to the other.
    """
    with pytest.raises(ValueError, match="Accuracy mismatch"):
        check_calibration_matches_run(
            {"backbone": "resnet50"},
            {"best_val_top1": 0.9456},
            CALIBRATION,
            config.CALIBRATION_MATCH_TOLERANCE,
        )


# ---------------------------------------------------------------------------
# calibration_to_params_and_metrics
# ---------------------------------------------------------------------------

def test_params_and_metrics_split():
    params, metrics = calibration_to_params_and_metrics(CALIBRATION)

    assert params == {
        "temperature": 0.7726,
        "abstention_threshold": 0.3481,
        "target_selective_accuracy": 0.95,
    }
    assert metrics == {
        "ece_before_calibration": 0.0547,
        "ece_after_calibration": 0.0369,
        "coverage": 0.9927,
        "selective_accuracy": 0.9506,
    }


# ---------------------------------------------------------------------------
# attach_serving_artifacts against a throwaway MLflow store
# ---------------------------------------------------------------------------

@pytest.fixture
def client_and_run(tmp_path, monkeypatch):
    """A temp MLflow store containing one finished 'training' run that looks
    like the real winning run: backbone param + best_val_top1 metric.

    The project tracks to the filesystem store (./mlruns), so the test uses
    the same backend. Newer MLflow versions refuse that backend unless this
    variable is set; older versions simply ignore it.
    """
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    client = MlflowClient(tracking_uri=tmp_path.as_uri())
    experiment_id = client.create_experiment("test-experiment")
    run = client.create_run(experiment_id)
    run_id = run.info.run_id
    client.log_param(run_id, "backbone", "resnet50")
    client.log_metric(run_id, "best_val_top1", RUN_BEST_VAL_TOP1)
    client.set_terminated(run_id)
    return client, run_id


def test_attach_logs_params_metrics_and_artifacts(client_and_run):
    client, run_id = client_and_run

    attached = attach_serving_artifacts(client, run_id, CALIBRATION, LABEL_MAP, {"Bengal": "cat"})
    assert attached is True

    run = client.get_run(run_id)
    assert float(run.data.params["temperature"]) == pytest.approx(0.7726)
    assert float(run.data.params["abstention_threshold"]) == pytest.approx(0.3481)
    assert run.data.metrics["coverage"] == pytest.approx(0.9927)
    assert run.data.metrics["selective_accuracy"] == pytest.approx(0.9506)
    assert run.data.metrics["ece_after_calibration"] == pytest.approx(0.0369)

    artifact_base = run.info.artifact_uri
    assert mlflow.artifacts.load_dict(f"{artifact_base}/{config.SERVING_CALIBRATION_FILE}") == CALIBRATION
    assert mlflow.artifacts.load_dict(f"{artifact_base}/{config.SERVING_LABEL_MAP_FILE}") == LABEL_MAP
    assert mlflow.artifacts.load_dict(f"{artifact_base}/{config.SERVING_BREED_TO_SPECIES_FILE}") == {"Bengal": "cat"}


def test_attach_is_a_noop_the_second_time(client_and_run):
    client, run_id = client_and_run

    assert attach_serving_artifacts(client, run_id, CALIBRATION, LABEL_MAP, {"Bengal": "cat"}) is True
    assert attach_serving_artifacts(client, run_id, CALIBRATION, LABEL_MAP, {"Bengal": "cat"}) is False

    # No duplicate metric points from the second call.
    assert len(client.get_metric_history(run_id, "coverage")) == 1


def test_mismatched_calibration_logs_nothing(client_and_run):
    client, run_id = client_and_run
    wrong_calibration = {**CALIBRATION, "overall_accuracy": 0.9456}

    with pytest.raises(ValueError, match="Accuracy mismatch"):
        attach_serving_artifacts(client, run_id, wrong_calibration, LABEL_MAP, {"Bengal": "cat"})

    run = client.get_run(run_id)
    assert "temperature" not in run.data.params
    assert "coverage" not in run.data.metrics
    assert client.list_artifacts(run_id, config.SERVING_ARTIFACT_DIR) == []