"""
Tests for MLflow Model Registry integration, quality gate evaluation, promotion, and rollback.

All tests run against an isolated temporary directory MLflow store — never touching
the project's production runs or mlruns/ folder.
"""

import pytest
import mlflow
from mlflow import MlflowClient
import torch

from pet_breed_classification import config
from pet_breed_classification.registry.register import (
    evaluate_quality_gate,
    get_production_model_version,
    promote_to_production,
    register_model,
    rollback_production,
)
from pet_breed_classification.registry.resolver import (
    ResolvedModelArtifacts,
    _parse_label_map_to_index,
    resolve_model_artifacts,
)

MODEL_NAME = "TestPetBreedClassifier"


# ---------------------------------------------------------------------------
# Unit tests: evaluate_quality_gate logic (pure function, no I/O)
# ---------------------------------------------------------------------------

def test_quality_gate_passes_when_no_production_model():
    passed, reason = evaluate_quality_gate(
        candidate_top1=0.88,
        production_top1=None,
    )
    assert passed is True
    assert "automatically passes" in reason


def test_quality_gate_passes_when_candidate_exceeds_production():
    passed, reason = evaluate_quality_gate(
        candidate_top1=0.95,
        production_top1=0.93,
        min_top1_delta=0.01,
    )
    assert passed is True
    assert "PASSED" in reason


def test_quality_gate_passes_within_allowed_tolerance():
    # Production is 0.94, candidate is 0.935, delta is 0.01 -> min bar is 0.930 -> passes
    passed, reason = evaluate_quality_gate(
        candidate_top1=0.935,
        production_top1=0.940,
        min_top1_delta=0.01,
    )
    assert passed is True
    assert "PASSED" in reason


def test_quality_gate_fails_when_drop_exceeds_tolerance():
    # Production is 0.94, candidate is 0.92, delta is 0.01 -> min bar is 0.93 -> fails
    passed, reason = evaluate_quality_gate(
        candidate_top1=0.92,
        production_top1=0.94,
        min_top1_delta=0.01,
    )
    assert passed is False
    assert "FAILED" in reason


def test_quality_gate_fails_on_uncalibrated_ece():
    # Top-1 satisfies bar, but ECE is 0.09 > max_ece 0.08
    passed, reason = evaluate_quality_gate(
        candidate_top1=0.95,
        production_top1=0.94,
        candidate_ece=0.095,
        max_ece=0.08,
    )
    assert passed is False
    assert "ECE" in reason


# ---------------------------------------------------------------------------
# Integration tests against a temporary MLflow store
# ---------------------------------------------------------------------------

@pytest.fixture
def test_mlflow(tmp_path, monkeypatch):
    """Creates a temporary MLflow tracking store."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    tracking_uri = tmp_path.as_uri()
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_id = client.create_experiment("test-registry-experiment")

    def create_fake_run(top1: float, ece: float = 0.03, backbone: str = "resnet50") -> str:
        run = client.create_run(experiment_id)
        run_id = run.info.run_id
        client.log_param(run_id, "backbone", backbone)
        client.log_metric(run_id, "best_val_top1", top1)
        client.log_metric(run_id, "val_ece", ece)
        client.set_terminated(run_id)
        return run_id

    return client, create_fake_run


def test_register_model_creates_version(test_mlflow):
    client, create_fake_run = test_mlflow
    run_id = create_fake_run(0.92)

    version = register_model(run_id=run_id, model_name=MODEL_NAME, client=client)

    assert version.name == MODEL_NAME
    assert version.version == 1
    assert version.run_id == run_id


def test_promote_initial_model_succeeds(test_mlflow):
    client, create_fake_run = test_mlflow
    run_id = create_fake_run(0.90)

    passed, version, reason = promote_to_production(
        candidate_run_id=run_id,
        model_name=MODEL_NAME,
        client=client,
    )

    assert passed is True
    assert version is not None
    assert version.version == 1

    # Verify alias and stage
    prod = get_production_model_version(model_name=MODEL_NAME, client=client)
    assert prod is not None
    assert prod.version == 1


def test_promote_candidate_passing_quality_gate(test_mlflow):
    client, create_fake_run = test_mlflow
    v1_run = create_fake_run(0.90)
    promote_to_production(candidate_run_id=v1_run, model_name=MODEL_NAME, client=client)

    # v2 candidate achieves 0.94 -> passes
    v2_run = create_fake_run(0.94)
    passed, v2_version, reason = promote_to_production(
        candidate_run_id=v2_run,
        model_name=MODEL_NAME,
        client=client,
    )

    assert passed is True
    assert v2_version.version == 2

    # Active production should now be version 2
    prod = get_production_model_version(model_name=MODEL_NAME, client=client)
    assert prod.version == 2


def test_promote_candidate_failing_quality_gate(test_mlflow):
    client, create_fake_run = test_mlflow
    v1_run = create_fake_run(0.94)
    promote_to_production(candidate_run_id=v1_run, model_name=MODEL_NAME, client=client)

    # v2 candidate achieves 0.88 (drop > 0.01) -> rejected
    v2_run = create_fake_run(0.88)
    passed, v2_version, reason = promote_to_production(
        candidate_run_id=v2_run,
        model_name=MODEL_NAME,
        min_top1_delta=0.01,
        client=client,
    )

    assert passed is False
    assert v2_version is None
    assert "FAILED" in reason

    # Active production remains version 1
    prod = get_production_model_version(model_name=MODEL_NAME, client=client)
    assert prod.version == 1


def test_rollback_production_version(test_mlflow):
    client, create_fake_run = test_mlflow
    v1_run = create_fake_run(0.90)
    promote_to_production(candidate_run_id=v1_run, model_name=MODEL_NAME, client=client)

    v2_run = create_fake_run(0.93)
    promote_to_production(candidate_run_id=v2_run, model_name=MODEL_NAME, client=client)

    assert get_production_model_version(model_name=MODEL_NAME, client=client).version == 2

    # Perform rollback to version 1
    rolled = rollback_production(to_version=1, model_name=MODEL_NAME, client=client)
    assert rolled.version == 1

    prod = get_production_model_version(model_name=MODEL_NAME, client=client)
    assert prod.version == 1


# ---------------------------------------------------------------------------
# Tests for Artifact Resolution and Local Caching
# ---------------------------------------------------------------------------

def test_parse_label_map_to_index():
    # Format 1: {breed: index}
    map1 = {"Abyssinian": 0, "Bengal": 1}
    assert _parse_label_map_to_index(map1) == {0: "Abyssinian", 1: "Bengal"}

    # Format 2: {index_str: breed}
    map2 = {"0": "Abyssinian", "1": "Bengal"}
    assert _parse_label_map_to_index(map2) == {0: "Abyssinian", 1: "Bengal"}

    assert _parse_label_map_to_index({}) == {}


def test_resolve_model_artifacts_explicit_checkpoint(tmp_path):
    dummy_weights = tmp_path / "resnet50_best.pt"
    torch.save({}, dummy_weights)

    artifacts = resolve_model_artifacts(
        checkpoint_dir=tmp_path,
        backbone_name="resnet50",
    )
    assert artifacts.source == "explicit_checkpoint"
    assert artifacts.checkpoint_dir == tmp_path
    assert artifacts.weights_path == dummy_weights


def test_resolve_model_artifacts_from_mlflow_registry(test_mlflow, tmp_path):
    client, create_fake_run = test_mlflow
    run_id = create_fake_run(0.95)

    # Log weights and serving sidecars to the run
    weights_path = tmp_path / "resnet50_best.pt"
    torch.save({"layer": 1}, weights_path)
    client.log_artifact(run_id, str(weights_path))

    client.log_dict(run_id, {"temperature": 0.82, "threshold": 0.45}, "serving/calibration.json")
    client.log_dict(run_id, {"Abyssinian": 0, "Bengal": 1}, "serving/label_map.json")
    client.log_dict(run_id, {"Abyssinian": "cat", "Bengal": "cat"}, "serving/breed_to_species.json")
    client.log_dict(run_id, {"resize_size": 256}, "resnet50_best_transform.json")

    promote_to_production(candidate_run_id=run_id, model_name=MODEL_NAME, client=client)

    cache_dir = tmp_path / "model_cache"
    artifacts = resolve_model_artifacts(
        model_name=MODEL_NAME,
        client=client,
        cache_dir=cache_dir,
    )

    assert artifacts.source == "mlflow_registry"
    assert artifacts.model_version == "v1"
    assert artifacts.temperature == 0.82
    assert artifacts.threshold == 0.45
    assert artifacts.index_to_breed == {0: "Abyssinian", 1: "Bengal"}
    assert artifacts.breed_to_species == {"Abyssinian": "cat", "Bengal": "cat"}
    assert artifacts.weights_path.exists()
    assert artifacts.checkpoint_dir == cache_dir / f"{MODEL_NAME}_v1"

    # Second call should reuse local cached artifacts without re-downloading
    cached_artifacts = resolve_model_artifacts(
        model_name=MODEL_NAME,
        client=client,
        cache_dir=cache_dir,
    )
    assert cached_artifacts.source == "mlflow_registry"
    assert cached_artifacts.weights_path == artifacts.weights_path


def test_resolve_model_artifacts_fallback_when_registry_missing(test_mlflow):
    client, _ = test_mlflow
    artifacts = resolve_model_artifacts(
        model_name="NonExistentModel",
        client=client,
    )
    assert artifacts.source == "local_fallback"
    assert artifacts.model_version == config.MODEL_VERSION

