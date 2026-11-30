"""
MLflow Model Registry integration and quality gate promotion.

Responsibilities:
- Register candidate models from completed MLflow runs into the Model Registry.
- Evaluate candidate runs against the active Production model using an accuracy/ECE quality gate:
      candidate_top1 >= production_top1 - min_top1_delta
- Assign or roll back the '@production' alias (and stage transition) when gates pass.
- Provide a clean CLI entry point for automation (e.g. Airflow DAG or CI runner).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import RestException

from pet_breed_classification import config


def get_client(tracking_uri: str | None = None) -> MlflowClient:
    """Create and return an MlflowClient instance."""
    return MlflowClient(tracking_uri=tracking_uri)


def register_model(
    run_id: str,
    model_name: str = config.MLFLOW_REGISTERED_MODEL_NAME,
    client: MlflowClient | None = None,
    tags: dict[str, str] | None = None,
    description: str | None = None,
) -> ModelVersion:
    """Register a trained run's model into the MLflow Model Registry.

    If the registered model does not yet exist, creates it. Returns the created
    ModelVersion entity.
    """
    client = client or get_client()

    try:
        client.get_registered_model(model_name)
    except Exception:
        # Create registered model if not found
        try:
            client.create_registered_model(model_name, description="Pet Breed Classification Production Models")
        except Exception:
            pass

    run = client.get_run(run_id)
    artifact_uri = run.info.artifact_uri
    backbone = run.data.params.get("backbone", "model")

    # Source points to the run's root artifact directory or logged model
    source = f"{artifact_uri.rstrip('/')}"

    version_desc = description or f"Registered from run {run_id} ({backbone})"
    model_version = client.create_model_version(
        name=model_name,
        source=source,
        run_id=run_id,
        description=version_desc,
        tags=tags or {},
    )

    return model_version


def get_production_model_version(
    model_name: str = config.MLFLOW_REGISTERED_MODEL_NAME,
    client: MlflowClient | None = None,
) -> ModelVersion | None:
    """Retrieve the active Production model version (by '@production' alias or 'Production' stage)."""
    client = client or get_client()

    # 1. Try modern alias '@production'
    try:
        return client.get_model_version_by_alias(model_name, "production")
    except Exception:
        pass

    # 2. Fall back to legacy stage 'Production'
    try:
        versions = client.get_latest_versions(model_name, stages=["Production"])
        if versions:
            return versions[0]
    except Exception:
        pass

    return None


def evaluate_quality_gate(
    candidate_top1: float,
    production_top1: float | None,
    min_top1_delta: float = 0.01,
    candidate_ece: float | None = None,
    max_ece: float | None = 0.08,
) -> tuple[bool, str]:
    """Pure evaluation of candidate metrics against production baseline.

    Gate criteria:
      1. candidate_top1 >= (production_top1 - min_top1_delta)
      2. If candidate_ece is provided and max_ece is set, candidate_ece <= max_ece.
    """
    if production_top1 is None:
        return True, "No current production model exists. Initial candidate automatically passes quality gate."

    min_required_top1 = production_top1 - min_top1_delta
    if candidate_top1 < min_required_top1:
        msg = (
            f"Quality gate FAILED: candidate top-1 ({candidate_top1:.4f}) is below "
            f"minimum threshold ({min_required_top1:.4f} = production {production_top1:.4f} - delta {min_top1_delta})."
        )
        return False, msg

    if candidate_ece is not None and max_ece is not None:
        if candidate_ece > max_ece:
            msg = (
                f"Quality gate FAILED: candidate ECE ({candidate_ece:.4f}) exceeds "
                f"maximum allowable calibration error ({max_ece:.4f})."
            )
            return False, msg

    msg = (
        f"Quality gate PASSED: candidate top-1 ({candidate_top1:.4f}) satisfies bar vs "
        f"production ({production_top1:.4f}) with tolerance delta {min_top1_delta}."
    )
    return True, msg


def promote_to_production(
    candidate_run_id: str,
    model_name: str = config.MLFLOW_REGISTERED_MODEL_NAME,
    min_top1_delta: float = 0.01,
    client: MlflowClient | None = None,
    dry_run: bool = False,
) -> tuple[bool, ModelVersion | None, str]:
    """Evaluate candidate run against production, register if needed, and promote if gate passes.

    Returns (passed, promoted_model_version, reason_message).
    """
    client = client or get_client()

    candidate_run = client.get_run(candidate_run_id)
    candidate_metrics = candidate_run.data.metrics

    candidate_top1 = candidate_metrics.get("best_val_top1")
    if candidate_top1 is None:
        candidate_top1 = candidate_metrics.get("val_top1")

    if candidate_top1 is None:
        raise ValueError(
            f"Candidate run {candidate_run_id} has neither 'best_val_top1' nor 'val_top1' logged in metrics."
        )

    candidate_ece = candidate_metrics.get("val_ece") or candidate_metrics.get("ece_after_calibration")

    # Fetch active production model metrics if available
    prod_version = get_production_model_version(model_name=model_name, client=client)
    prod_top1 = None

    if prod_version is not None:
        try:
            prod_run = client.get_run(prod_version.run_id)
            prod_top1 = prod_run.data.metrics.get("best_val_top1") or prod_run.data.metrics.get("val_top1")
        except Exception:
            prod_top1 = None

    passed, reason = evaluate_quality_gate(
        candidate_top1=candidate_top1,
        production_top1=prod_top1,
        min_top1_delta=min_top1_delta,
        candidate_ece=candidate_ece,
    )

    if not passed:
        return False, None, reason

    if dry_run:
        return True, None, f"[DRY RUN] {reason}"

    # Register candidate if not already registered under this model_name
    registered_versions = client.search_model_versions(f"name = '{model_name}'")
    matching_version = next((v for v in registered_versions if v.run_id == candidate_run_id), None)

    if matching_version is None:
        matching_version = register_model(run_id=candidate_run_id, model_name=model_name, client=client)

    target_version_number = matching_version.version

    # Set modern alias '@production'
    client.set_registered_model_alias(model_name, "production", target_version_number)

    # Also transition legacy stage for backward compatibility with older tools
    try:
        client.transition_model_version_stage(
            name=model_name,
            version=target_version_number,
            stage="Production",
            archive_existing_versions=True,
        )
    except Exception:
        pass

    return True, matching_version, reason


def rollback_production(
    to_version: int | str,
    model_name: str = config.MLFLOW_REGISTERED_MODEL_NAME,
    client: MlflowClient | None = None,
) -> ModelVersion:
    """Roll back the Production model to a specific prior registered version."""
    client = client or get_client()
    target_version = str(to_version)

    # Validate target version exists
    version_obj = client.get_model_version(model_name, target_version)

    client.set_registered_model_alias(model_name, "production", target_version)
    try:
        client.transition_model_version_stage(
            name=model_name,
            version=target_version,
            stage="Production",
            archive_existing_versions=True,
        )
    except Exception:
        pass

    return version_obj


def main() -> None:
    """CLI entry point for model registration, promotion, and rollback."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Register subcommand
    reg_parser = subparsers.add_parser("register", help="Register a run as a model version.")
    reg_parser.add_argument("--run-id", required=True, help="MLflow run ID to register.")
    reg_parser.add_argument("--model-name", default=config.MLFLOW_REGISTERED_MODEL_NAME, help="Model name.")

    # Promote subcommand
    prom_parser = subparsers.add_parser("promote", help="Evaluate quality gate and promote candidate run.")
    prom_parser.add_argument("--candidate-run-id", required=True, help="Candidate run ID.")
    prom_parser.add_argument("--model-name", default=config.MLFLOW_REGISTERED_MODEL_NAME, help="Model name.")
    prom_parser.add_argument("--min-delta", type=float, default=0.01, help="Allowed top-1 drop below production.")
    prom_parser.add_argument("--dry-run", action="store_true", help="Simulate promotion without applying changes.")

    # Rollback subcommand
    roll_parser = subparsers.add_parser("rollback", help="Roll back production to a specific version.")
    roll_parser.add_argument("--to-version", required=True, help="Target model version number.")
    roll_parser.add_argument("--model-name", default=config.MLFLOW_REGISTERED_MODEL_NAME, help="Model name.")

    args = parser.parse_args()
    client = get_client()

    if args.command == "register":
        version = register_model(run_id=args.run_id, model_name=args.model_name, client=client)
        print(f"Registered run {args.run_id} as '{args.model_name}' version {version.version}")

    elif args.command == "promote":
        passed, version, reason = promote_to_production(
            candidate_run_id=args.candidate_run_id,
            model_name=args.model_name,
            min_top1_delta=args.min_delta,
            client=client,
            dry_run=args.dry_run,
        )
        print(reason)
        if not passed:
            sys.exit(1)
        if version is not None:
            print(f"Successfully promoted version {version.version} of '{args.model_name}' to Production.")

    elif args.command == "rollback":
        version = rollback_production(to_version=args.to_version, model_name=args.model_name, client=client)
        print(f"Rolled back '{args.model_name}' Production alias to version {version.version}.")


if __name__ == "__main__":
    main()
