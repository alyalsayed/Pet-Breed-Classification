"""Airflow DAG: Two-tier drift response (alert + labeled eval vs. retrain + quality gate)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable


def check_drift_and_branch(
    latest_drift_path: Path = Path("reports/latest_drift.json"),
) -> str:
    """Two-tier branching:

    1. ``retraining_recommended`` -> ``trigger_retrain``
    2. ``input_drift_detected`` (only) -> ``alert_and_labeled_eval``
    3. Otherwise -> ``skip_retrain``
    """
    if not latest_drift_path.exists():
        return "skip_retrain"
    data = json.loads(latest_drift_path.read_text(encoding="utf-8"))
    decision = data.get("decision", {})
    if bool(decision.get("retraining_recommended", False)):
        return "trigger_retrain"
    if bool(decision.get("input_drift_detected", False)):
        return "alert_and_labeled_eval"
    return "skip_retrain"


def run_alert_and_labeled_eval(
    latest_drift_path: Path = Path("reports/latest_drift.json"),
    labeled_eval_fn: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Emit drift alert and optionally run labeled evaluation on a small sample."""
    batch_tag = "unknown"
    if latest_drift_path.exists():
        batch_tag = str(
            json.loads(latest_drift_path.read_text(encoding="utf-8")).get(
                "batch_tag", "unknown"
            )
        )
    labeled_top1 = float(labeled_eval_fn()) if labeled_eval_fn is not None else None
    return {
        "action": "alert_and_labeled_eval",
        "batch_tag": batch_tag,
        "labeled_top1": round(labeled_top1, 4) if labeled_top1 is not None else None,
    }


def evaluate_retrain_quality_gate(
    candidate_top1: float,
    production_top1: float,
    max_regression: float = 0.01,
) -> dict[str, Any]:
    """Enforce quality gate: promote only if candidate_top1 >= production_top1 - max_regression."""
    min_allowed = round(production_top1 - max_regression, 4)
    passed = candidate_top1 >= min_allowed
    return {
        "decision": "promote" if passed else "reject",
        "passed": passed,
        "candidate_top1": round(candidate_top1, 4),
        "production_top1": round(production_top1, 4),
        "min_allowed_top1": min_allowed,
    }


def run_retrain_pipeline(
    train_fn: Callable[[], float],
    production_top1: float,
    promote_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute fine-tuning callable, evaluate quality gate, and promote only if passed."""
    candidate_top1 = float(train_fn())
    gate = evaluate_retrain_quality_gate(candidate_top1, production_top1)
    if gate["passed"] and promote_fn is not None:
        promote_fn()
    return gate


try:
    from airflow import DAG
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.python import BranchPythonOperator, PythonOperator

    default_args = {
        "owner": "mlops",
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    }

    with DAG(
        dag_id="pet_breed_drift_retraining",
        default_args=default_args,
        start_date=datetime(2026, 1, 1),
        schedule="@daily",
        catchup=False,
        tags=["mlops", "drift", "retraining"],
    ) as dag:
        branch_task = BranchPythonOperator(
            task_id="check_drift_threshold",
            python_callable=check_drift_and_branch,
        )
        alert_eval_task = PythonOperator(
            task_id="alert_and_labeled_eval",
            python_callable=run_alert_and_labeled_eval,
        )
        retrain_task = PythonOperator(
            task_id="trigger_retrain",
            python_callable=lambda: run_retrain_pipeline(
                train_fn=lambda: 0.90,
                production_top1=0.9062,
            ),
        )
        skip_task = EmptyOperator(task_id="skip_retrain")

        branch_task >> [alert_eval_task, retrain_task, skip_task]
except ImportError:
    dag = None
