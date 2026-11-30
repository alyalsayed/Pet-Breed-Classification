"""
Model artifact resolution and local caching for serving.

Responsibilities:
- Resolve production model artifacts from MLflow Model Registry (@production alias).
- Cache downloaded artifacts (weights, transforms, label maps, species maps, calibration parameters)
  in a dedicated local cache directory to ensure fast, offline-capable startups.
- Provide automatic, graceful fallback to local models/ directories if MLflow is offline or unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any

from mlflow import MlflowClient

from pet_breed_classification import config
from pet_breed_classification.data.manifest import load_index_to_breed
from pet_breed_classification.inference.predictor import (
    default_checkpoint_dir,
    load_breed_to_species,
    load_calibration_params,
)
from pet_breed_classification.registry.register import (
    get_client,
    get_production_model_version,
)

logger = logging.getLogger(__name__)


@dataclass
class ResolvedModelArtifacts:
    """Encapsulates all resolved artifacts and serving sidecars needed for inference."""

    checkpoint_dir: Path
    weights_path: Path
    transform_metadata: dict[str, Any]
    index_to_breed: dict[int, str]
    breed_to_species: dict[str, str]
    temperature: float
    threshold: float
    model_version: str
    source: str  # "explicit_checkpoint", "mlflow_registry", or "local_fallback"


def _parse_label_map_to_index(label_map: dict[str, Any]) -> dict[int, str]:
    """Parse label map dictionary whether formatted as {breed: idx} or {idx_str: breed}."""
    if not label_map:
        return {}
    first_k, first_v = next(iter(label_map.items()))
    if isinstance(first_v, int) or (isinstance(first_v, str) and first_v.isdigit() and not str(first_k).isdigit()):
        return {int(idx): str(breed) for breed, idx in label_map.items()}
    return {int(idx): str(breed) for idx, breed in label_map.items()}


def _fallback_to_local(
    checkpoint_dir: Path | None = None,
    backbone_name: str = "resnet50",
    source: str = "local_fallback",
) -> ResolvedModelArtifacts:
    """Fall back to local checkpoint directory and static repository metadata."""
    fallback_dir = checkpoint_dir or default_checkpoint_dir()
    weights_path = fallback_dir / f"{backbone_name}_best.pt"
    transform_path = fallback_dir / f"{backbone_name}_best_transform.json"

    temperature, threshold = load_calibration_params(fallback_dir, backbone_name)
    try:
        index_to_breed = load_index_to_breed()
    except Exception:
        index_to_breed = {}

    try:
        breed_to_species = load_breed_to_species()
    except Exception:
        breed_to_species = {}

    transform_metadata: dict[str, Any] = {}
    if transform_path.exists():
        try:
            with transform_path.open() as f:
                transform_metadata = json.load(f)
        except Exception as exc:
            logger.warning("Could not read transform metadata from %s: %s", transform_path, exc)

    return ResolvedModelArtifacts(
        checkpoint_dir=fallback_dir,
        weights_path=weights_path,
        transform_metadata=transform_metadata,
        index_to_breed=index_to_breed,
        breed_to_species=breed_to_species,
        temperature=temperature,
        threshold=threshold,
        model_version=config.MODEL_VERSION,
        source=source,
    )


def _download_file(
    client: MlflowClient,
    run_id: str,
    artifact_rel_path: str,
    dest_path: Path,
) -> bool:
    """Download a single artifact from MLflow via client or direct HTTP fallback."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Try standard MLflow client download
    try:
        downloaded = client.download_artifacts(run_id, artifact_rel_path, dst_path=str(dest_path.parent))
        p = Path(downloaded)
        if p.exists() and p.is_file():
            if p.resolve() != dest_path.resolve():
                shutil.copy2(p, dest_path)
            return True
    except Exception as exc:
        logger.debug("client.download_artifacts failed for %s: %s", artifact_rel_path, exc)

    # 2. Direct HTTP fallback from MLflow server (/get-artifact)
    uri_str = getattr(client, "tracking_uri", "") or ""
    if not uri_str and hasattr(client, "_tracking_client"):
        uri_str = getattr(client._tracking_client, "tracking_uri", "") or ""

    if uri_str.startswith("http://") or uri_str.startswith("https://"):
        try:
            import urllib.request
            import zipfile

            url = f"{uri_str.rstrip('/')}/get-artifact?path={artifact_rel_path}&run_uuid={run_id}"
            with urllib.request.urlopen(url, timeout=15) as resp:
                content_type = (resp.headers.get("Content-Type") or "").lower()
                if resp.status != 200 or "text/html" in content_type:
                    return False
                data = resp.read()
                if not data:
                    return False
                if dest_path.suffix == ".json":
                    json.loads(data.decode("utf-8"))
                dest_path.write_bytes(data)
                if dest_path.suffix == ".pt" and not zipfile.is_zipfile(dest_path):
                    dest_path.unlink(missing_ok=True)
                    return False
                logger.info("Successfully fetched %s directly over HTTP from %s", artifact_rel_path, uri_str)
                return True
        except Exception as http_exc:
            dest_path.unlink(missing_ok=True)
            logger.debug("Direct HTTP fetch failed for %s from %s: %s", artifact_rel_path, uri_str, http_exc)

    return False


def resolve_model_artifacts(
    checkpoint_dir: Path | str | None = None,
    model_name: str = config.MLFLOW_REGISTERED_MODEL_NAME,
    alias: str = "production",
    backbone_name: str = "resnet50",
    cache_dir: Path | str | None = None,
    client: MlflowClient | None = None,
) -> ResolvedModelArtifacts:
    """Resolve and cache model artifacts from MLflow registry or local fallback.

    Resolution Strategy:
    1. If `checkpoint_dir` is explicitly provided, use it directly (source='explicit_checkpoint').
    2. Otherwise, attempt to query the MLflow Model Registry for the active `@production` alias.
       - Cache model weights and serving sidecars to `cache_dir / {model_name}_v{version}`.
       - If cached files exist, load immediately without redundant re-downloads.
    3. If MLflow is unreachable or no production version is found, fall back cleanly to local
       checkpoint directory `models/candidate_masked-gnu-592` or `models/` (source='local_fallback').
    """
    if checkpoint_dir is None and os.environ.get("CHECKPOINT_DIR"):
        checkpoint_dir = Path(os.environ["CHECKPOINT_DIR"])

    if checkpoint_dir is not None:
        explicit_path = Path(checkpoint_dir)
        return _fallback_to_local(
            checkpoint_dir=explicit_path,
            backbone_name=backbone_name,
            source="explicit_checkpoint",
        )

    try:
        client = client or get_client()
        prod_version = get_production_model_version(model_name=model_name, client=client)

        if prod_version is not None:
            run_id = prod_version.run_id
            version_str = str(prod_version.version)

            cache_root = Path(cache_dir or config.DEFAULT_MODEL_CACHE_DIR)
            target_cache_dir = cache_root / f"{model_name}_v{version_str}"
            target_cache_dir.mkdir(parents=True, exist_ok=True)

            weights_path = target_cache_dir / f"{backbone_name}_best.pt"
            transform_path = target_cache_dir / f"{backbone_name}_best_transform.json"
            cal_path = target_cache_dir / "calibration.json"
            label_map_path = target_cache_dir / "label_map.json"
            breed_species_path = target_cache_dir / "breed_to_species.json"

            # 1. Download / populate serving sidecars if missing
            sidecars_present = cal_path.exists() and label_map_path.exists() and breed_species_path.exists()
            if not sidecars_present:
                _download_file(client, run_id, config.SERVING_CALIBRATION_FILE, cal_path)
                _download_file(client, run_id, config.SERVING_LABEL_MAP_FILE, label_map_path)
                _download_file(client, run_id, config.SERVING_BREED_TO_SPECIES_FILE, breed_species_path)

                serving_subdir = target_cache_dir / config.SERVING_ARTIFACT_DIR
                if serving_subdir.exists():
                    for sidecar, dest in [
                        ("calibration.json", cal_path),
                        ("label_map.json", label_map_path),
                        ("breed_to_species.json", breed_species_path),
                    ]:
                        src = serving_subdir / sidecar
                        if src.exists() and not dest.exists():
                            shutil.copy2(src, dest)

            # 2. Download / populate weights if missing
            if not weights_path.exists():
                download_success = _download_file(client, run_id, f"{backbone_name}_best.pt", weights_path)

                if not download_success:
                    # Look in local run directories or models folder
                    run = None
                    try:
                        run = client.get_run(run_id)
                    except Exception:
                        pass

                    run_name = run.info.run_name if run and run.info else ""
                    exp_id = run.info.experiment_id if run and run.info else "1"

                    candidate_locations = [
                        Path("mlruns") / exp_id / run_id / "artifacts" / f"{backbone_name}_best.pt",
                        Path("models") / f"candidate_{run_name}" / f"{backbone_name}_best.pt" if run_name else None,
                        Path("models") / f"{backbone_name}_best.pt",
                    ]
                    for candidate in filter(None, candidate_locations):
                        if candidate.exists():
                            shutil.copy2(candidate, weights_path)
                            candidate_transform = candidate.with_name(f"{backbone_name}_best_transform.json")
                            if candidate_transform.exists() and not transform_path.exists():
                                shutil.copy2(candidate_transform, transform_path)
                            break

            # 3. Download / populate transform sidecar if missing
            if not transform_path.exists():
                _download_file(client, run_id, f"{backbone_name}_best_transform.json", transform_path)

            # If weights were successfully acquired, construct the resolved bundle
            if weights_path.exists():
                # Calibration parameters
                if cal_path.exists():
                    with cal_path.open() as f:
                        cal_data = json.load(f)
                    temperature = float(cal_data.get("temperature", config.TEMPERATURE_INIT))
                    threshold = float(cal_data.get("threshold", 0.0))
                else:
                    temperature, threshold = load_calibration_params(target_cache_dir, backbone_name)

                # Label map
                if label_map_path.exists():
                    with label_map_path.open() as f:
                        index_to_breed = _parse_label_map_to_index(json.load(f))
                else:
                    index_to_breed = load_index_to_breed()

                # Breed to species
                if breed_species_path.exists():
                    with breed_species_path.open() as f:
                        breed_to_species = json.load(f)
                else:
                    breed_to_species = load_breed_to_species()

                # Transform metadata
                transform_metadata = {}
                if transform_path.exists():
                    try:
                        with transform_path.open() as f:
                            transform_metadata = json.load(f)
                    except Exception:
                        pass

                return ResolvedModelArtifacts(
                    checkpoint_dir=target_cache_dir,
                    weights_path=weights_path,
                    transform_metadata=transform_metadata,
                    index_to_breed=index_to_breed,
                    breed_to_species=breed_to_species,
                    temperature=temperature,
                    threshold=threshold,
                    model_version=f"v{version_str}",
                    source="mlflow_registry",
                )
    except Exception as exc:
        logger.warning(
            "Could not resolve model from MLflow registry (%s). Falling back to local checkpoint.",
            exc,
        )

    return _fallback_to_local(backbone_name=backbone_name, source="local_fallback")
