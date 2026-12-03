"""Prometheus metrics instrumentation for Pet Breed Classification API."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REQUEST_COUNT = Counter(
    "pet_breed_requests_total",
    "Total API requests by endpoint, HTTP status, and model version",
    ["endpoint", "status", "model_version"],
)

REQUEST_LATENCY = Histogram(
    "pet_breed_request_latency_seconds",
    "API request latency in seconds",
    ["endpoint", "model_version"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

PREDICTION_DECISIONS = Counter(
    "pet_breed_predictions_total",
    "Total prediction decisions (accepted vs uncertain)",
    ["decision", "model_version"],
)

ABSTENTION_RATE = Gauge(
    "pet_breed_abstention_rate",
    "Cumulative fraction of uncertain (abstained) predictions",
    ["model_version"],
)

DRIFT_EMBEDDING_MMD = Gauge(
    "pet_breed_embedding_mmd2",
    "Latest batch embedding MMD^2 drift score",
)

DRIFT_PIXEL_KS = Gauge(
    "pet_breed_pixel_max_ks",
    "Latest batch pixel-statistics max KS drift score",
)

DRIFT_CONFIDENCE_KS = Gauge(
    "pet_breed_confidence_ks",
    "Latest batch confidence KS drift score",
)

_STATS_LOCK = Lock()
_DECISION_COUNTS: dict[str, list[int]] = {}  # model_version -> [total, uncertain]


def record_request_metrics(
    endpoint: str,
    status_code: int,
    latency_seconds: float,
    model_version: str,
    decision: str | None = None,
) -> None:
    """Record request count, latency, and optional prediction abstention metrics."""
    REQUEST_COUNT.labels(
        endpoint=endpoint,
        status=str(status_code),
        model_version=model_version,
    ).inc()
    REQUEST_LATENCY.labels(endpoint=endpoint, model_version=model_version).observe(
        max(0.0, latency_seconds)
    )
    if decision is not None:
        PREDICTION_DECISIONS.labels(
            decision=decision, model_version=model_version
        ).inc()
        with _STATS_LOCK:
            counts = _DECISION_COUNTS.setdefault(model_version, [0, 0])
            counts[0] += 1
            if decision == "uncertain":
                counts[1] += 1
            ABSTENTION_RATE.labels(model_version=model_version).set(
                counts[1] / max(1, counts[0])
            )


def refresh_drift_gauges(
    latest_drift_path: Path = Path("reports/latest_drift.json"),
) -> None:
    """Update Prometheus drift gauges from reports/latest_drift.json if present."""
    if not latest_drift_path.exists():
        return
    try:
        data = json.loads(latest_drift_path.read_text(encoding="utf-8"))
        emb_mmd = float(data.get("embedding_drift", {}).get("mmd2", 0.0))
        pix_ks = float(data.get("pixel_drift", {}).get("max_ks_stat", 0.0))
        conf_ks = float(data.get("confidence_drift", {}).get("ks_stat", 0.0))
        DRIFT_EMBEDDING_MMD.set(emb_mmd)
        DRIFT_PIXEL_KS.set(pix_ks)
        DRIFT_CONFIDENCE_KS.set(conf_ks)
    except Exception:
        pass


def render_metrics() -> tuple[bytes, str]:
    """Refresh drift gauges and return (prometheus_payload, content_type)."""
    refresh_drift_gauges()
    return generate_latest(), CONTENT_TYPE_LATEST
