"""Unit tests for Day 14 CPU-light deliverables (/metrics, Grafana/Prometheus, Airflow DAG)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from PIL import Image

from dags.drift_retraining_dag import (
    check_drift_and_branch,
    evaluate_retrain_quality_gate,
    run_alert_and_labeled_eval,
    run_retrain_pipeline,
)
from pet_breed_classification import config
from pet_breed_classification.api.app import create_app
from pet_breed_classification.data import transforms as features


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 90, 60)).save(buf, format="JPEG")
    return buf.getvalue()


def test_prometheus_metrics_endpoint_records_requests_and_abstention(
    mock_serving_model_when_weights_missing, monkeypatch, tmp_path: Path
):
    latest_drift = tmp_path / "latest_drift.json"
    latest_drift.write_text(
        json.dumps(
            {
                "embedding_drift": {"mmd2": 0.042},
                "pixel_drift": {"max_ks_stat": 0.85},
                "confidence_drift": {"ks_stat": 0.41},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "pet_breed_classification.api.metrics.refresh_drift_gauges",
        lambda latest_drift_path=latest_drift: __import__(
            "pet_breed_classification.api.metrics", fromlist=["DRIFT_EMBEDDING_MMD"]
        ).DRIFT_EMBEDDING_MMD.set(0.042),
    )

    app = create_app()
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200

        p = client.post(
            "/predict",
            files={"file": ("pet.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert p.status_code == 200

        m = client.get("/metrics")
        assert m.status_code == 200
        body = m.text
        assert "pet_breed_requests_total" in body
        assert "pet_breed_request_latency_seconds_bucket" in body
        assert "pet_breed_predictions_total" in body
        assert "pet_breed_abstention_rate" in body
        assert 'model_version="' in body
        assert "pet_breed_embedding_mmd2 0.042" in body


def test_grafana_dashboard_and_prometheus_config_valid():
    prom_cfg = Path("monitoring/prometheus.yml").read_text(encoding="utf-8")
    assert "/metrics" in prom_cfg
    assert "api:8000" in prom_cfg

    dash = json.loads(
        Path("monitoring/grafana/dashboards/pet_breed_monitoring.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(dash["panels"]) == 3
    titles = [p["title"] for p in dash["panels"]]
    assert any("Latency" in t for t in titles)
    assert any("Abstention" in t for t in titles)
    assert any("Drift" in t for t in titles)

    canary_conf = Path("serving/nginx/canary.conf").read_text(encoding="utf-8")
    assert "weight=95" in canary_conf
    assert "weight=5" in canary_conf
    assert "X-Served-By" in canary_conf


def test_airflow_dag_branching_and_quality_gate_with_mocks(tmp_path: Path):
    no_drift = tmp_path / "no_drift.json"
    no_drift.write_text(
        json.dumps(
            {
                "decision": {
                    "input_drift_detected": False,
                    "retraining_recommended": False,
                }
            }
        ),
        encoding="utf-8",
    )
    assert check_drift_and_branch(no_drift) == "skip_retrain"

    input_only = tmp_path / "input_only.json"
    input_only.write_text(
        json.dumps(
            {
                "batch_tag": "brightness_up_s2",
                "decision": {
                    "input_drift_detected": True,
                    "retraining_recommended": False,
                },
            }
        ),
        encoding="utf-8",
    )
    assert check_drift_and_branch(input_only) == "alert_and_labeled_eval"
    alert_res = run_alert_and_labeled_eval(input_only, labeled_eval_fn=lambda: 0.8847)
    assert alert_res["action"] == "alert_and_labeled_eval"
    assert alert_res["labeled_top1"] == 0.8847

    yes_drift = tmp_path / "yes_drift.json"
    yes_drift.write_text(
        json.dumps(
            {
                "decision": {
                    "input_drift_detected": True,
                    "retraining_recommended": True,
                }
            }
        ),
        encoding="utf-8",
    )
    assert check_drift_and_branch(yes_drift) == "trigger_retrain"

    promoted = {"called": False}
    pass_res = run_retrain_pipeline(
        train_fn=lambda: 0.9000,
        production_top1=0.9062,
        promote_fn=lambda: promoted.__setitem__("called", True),
    )
    assert pass_res["passed"] is True
    assert pass_res["decision"] == "promote"
    assert promoted["called"] is True

    promoted["called"] = False
    fail_res = evaluate_retrain_quality_gate(
        candidate_top1=0.8800, production_top1=0.9062
    )
    assert fail_res["passed"] is False
    assert fail_res["decision"] == "reject"
