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
    monitoring_snapshot,
    recorded_reviews,
    require_roots,
    verify_batch_prefix,
)
from ashare_quant.monitoring.performance_observation.storage import (
    normalize_observation_lineage,
    quarantine_legacy_frame,
    read_observation_artifact,
)
from ashare_quant.monitoring.performance_observation.supplement import observation_directories
from ashare_quant.monitoring.performance_observation.timing import TimingLedger


def load_observation_sources(
    reports_root: Path,
    as_of: str,
    *,
    runs_root: Path | None = None,
    settings: AppSettings | None = None,
    include_supplement: bool = False,
) -> ObservationSources:
    """Load complete observation batches through as-of and validate all lineage."""

    root = reports_root / "performance_observation"
    if not root.is_dir():
        raise DataValidationError(f"performance observation root is missing: {root}")
    if settings is not None and (reports_root / "shadow_publication_qualifications").exists():
        require_roots(settings, reports_root, runs_root)
        with monitoring_snapshot(settings, as_of):
            directories = observation_directories(
                root, as_of, include_supplement=include_supplement
            )
            reviews = recorded_reviews(settings, (p for _, p in directories), as_of)
            return _load(reports_root, as_of, runs_root, reviews, directories)
    if include_supplement:
        raise DataValidationError("supplement requires configured qualification review")
    return _load(reports_root, as_of, runs_root, None, observation_directories(root, as_of))


def _load(
    reports_root: Path,
    as_of: str,
    runs_root: Path | None,
    reviews: Reviews | None,
    directories: list[tuple[str, Path]],
) -> ObservationSources:
    frames: list[pd.DataFrame] = []
    manifests: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    model_lineage: dict[str, dict[str, Any]] = {}
    history_hashes: dict[str, str] = {}
    timing = TimingLedger(reports_root, runs_root)
    restricted: set[str] = set()
    backlog = None
    adjustment_exclusions = 0
    reconcile = any(key != path.name for key, path in directories)
    if not directories:
        raise DataValidationError(f"no performance observations exist through {as_of}")
    for key, directory in directories:
        artifact = read_observation_artifact(
            directory, lineage=model_lineage, history_hashes=history_hashes, reviews=reviews
        )
        if artifact is None:
            raise DataValidationError(f"incomplete performance observation artifact: {directory}")
        frame, manifest = artifact
        validate_source_manifest(manifest, directory.name)
        verify_batch_prefix(manifest, timing)
        timing.audit(frame, manifest, complete_history=True)
        metrics_path = directory / "metrics.json"
        if file_sha256(metrics_path) != manifest.get("metrics_file_sha256"):
            raise DataValidationError("performance observation metrics hash mismatch")
        history_hashes[key] = manifest["observation_hash"]
        if directory.name == as_of:
            backlog = manifest.get("coverage", {}).get("backlog_rows")
        restricted.update(manifest.get("shadow_qualifications", {}))
        if reconcile:
            adjustment_exclusions += quarantine_legacy_frame(directory, frame, manifest)
        frames.append(frame)
        manifests.append(_source_identity(directory.name, manifest))
        if key != directory.name:
            manifests[-1]["supplement_of"] = manifest["shadow_selection"]["parent_manifest_sha256"]
        source_hashes[key] = canonical_payload_hash(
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
        restricted_dates=tuple(sorted(restricted)),
        backlog_rows=backlog,
        adjustment_exclusions=adjustment_exclusions,
    )


def _source_identity(date: str, manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "observation_as_of": date,
        "observation_hash": manifest.get("observation_hash"),
        "source_identity_hash": manifest.get("source_identity_hash"),
        "row_count": manifest.get("row_count"),
        "available_rows": manifest.get("available_rows"),
    }
