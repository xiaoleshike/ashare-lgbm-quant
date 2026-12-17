"""Load only immutable Phase 2.7.3C observation artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.monitoring.performance.schemas import ObservationSources
from ashare_quant.monitoring.performance.validation import (
    validate_observation_frame,
    validate_source_manifest,
)
from ashare_quant.monitoring.performance_observation.admission import (
    Reviews,
    monitor_reviews,
    monitoring_snapshot,
    require_roots,
)
from ashare_quant.monitoring.performance_observation.storage import (
    normalize_observation_lineage,
    read_observation_artifact,
)
from ashare_quant.monitoring.performance_observation.timing import TimingLedger


def load_observation_sources(
    reports_root: Path,
    as_of: str,
    *,
    runs_root: Path | None = None,
    settings: AppSettings | None = None,
) -> ObservationSources:
    """Load complete observation batches through as-of and validate all lineage."""

    root = reports_root / "performance_observation"
    if not root.is_dir():
        raise DataValidationError(f"performance observation root is missing: {root}")
    if settings is not None and (reports_root / "shadow_publication_qualifications").exists():
        require_roots(settings, reports_root, runs_root)
        with monitoring_snapshot(settings, as_of):
            return _load(reports_root, as_of, runs_root, monitor_reviews(settings, root, as_of))
    return _load(reports_root, as_of, runs_root, None)


def _load(
    reports_root: Path, as_of: str, runs_root: Path | None, reviews: Reviews | None
) -> ObservationSources:
    root = reports_root / "performance_observation"
    frames: list[pd.DataFrame] = []
    manifests: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    model_lineage: dict[str, dict[str, Any]] = {}
    history_hashes: dict[str, str] = {}
    timing = TimingLedger(reports_root, runs_root)
    directories = sorted(path for path in root.iterdir() if path.is_dir() and path.name <= as_of)
    if not directories:
        raise DataValidationError(f"no performance observations exist through {as_of}")
    for directory in directories:
        artifact = read_observation_artifact(
            directory, lineage=model_lineage, history_hashes=history_hashes, reviews=reviews
        )
        if artifact is None:
            raise DataValidationError(f"incomplete performance observation artifact: {directory}")
        frame, manifest = artifact
        validate_source_manifest(manifest, directory.name)
        timing.audit(frame, manifest, complete_history=True)
        metrics_path = directory / "metrics.json"
        if file_sha256(metrics_path) != manifest.get("metrics_file_sha256"):
            raise DataValidationError("performance observation metrics hash mismatch")
        history_hashes[directory.name] = manifest["observation_hash"]
        frames.append(frame)
        manifests.append(_source_identity(directory.name, manifest))
        source_hashes[directory.name] = canonical_payload_hash(
            {
                "manifest": json.loads((directory / "manifest.json").read_text(encoding="utf-8")),
                "manifest_file_sha256": file_sha256(directory / "manifest.json"),
            }
        )
    combined = normalize_observation_lineage(pd.concat(frames, ignore_index=True))
    validate_observation_frame(combined, as_of)
    ordered = combined.sort_values(
        ["model_id", "horizon", "signal_date", "ts_code"], kind="mergesort"
    ).reset_index(drop=True)
    return ObservationSources(
        observations=ordered,
        prospective=timing.eligible(ordered),
        shadow_timing=timing.summary(),
        source_manifests=tuple(manifests),
        source_hashes=source_hashes,
        model_lineage=model_lineage,
    )


def _source_identity(date: str, manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "observation_as_of": date,
        "observation_hash": manifest.get("observation_hash"),
        "source_identity_hash": manifest.get("source_identity_hash"),
        "row_count": manifest.get("row_count"),
        "available_rows": manifest.get("available_rows"),
    }
