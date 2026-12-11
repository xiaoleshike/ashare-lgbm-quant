"""Exact historical shadow publication evidence, separate from current production gates."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.orchestration.publication import _find_run_manifest, _read_json


def historical_shadow_publication(
    *,
    reports_root: Path,
    runs_root: Path,
    directory: Path,
    manifest: dict[str, Any],
    signal_date: str,
) -> dict[str, Any] | None:
    """Resolve a superseded source by its explicit run ID; return its publication result.

    None delegates to the unchanged current-publication validator. This is not a
    fallback for a failed current validator or a missing/corrupt current summary.
    """

    summary_path = reports_root / signal_date / "production_summary.json"
    if not summary_path.is_file():
        return None
    summary = _read_json(summary_path, "production summary")
    if (
        summary.get("artifact_name") != "production_daily_summary"
        or summary.get("as_of") != signal_date
        or not isinstance(summary.get("run_id"), str)
        or not summary["run_id"]
    ):
        return None
    if summary["run_id"] == manifest.get("production_run_id"):
        return None

    run_id = _identifier(manifest.get("production_run_id"), "production_run_id")
    try:
        if datetime.strptime(signal_date, "%Y%m%d").strftime("%Y%m%d") != signal_date:
            raise ValueError("not canonical YYYYMMDD")
    except ValueError as error:
        raise DataValidationError("historical shadow has invalid signal date") from error
    path = _find_run_manifest(runs_root, run_id)
    _require_contained(path, runs_root)
    run = _read_json(path, "historical production run manifest")
    expected = {
        "schema_version": 1,
        "pipeline_type": "production_daily",
        "run_id": run_id,
        "production_run_id": run_id,
        "as_of": signal_date,
        "status": "success",
        "shadow_run_id": manifest.get("shadow_run_id"),
    }
    for key, value in expected.items():
        if run.get(key) != value or value is None:
            raise DataValidationError(f"historical production run {key} mismatch: run_id={run_id}")
    if run.get("resolved_as_of", signal_date) != signal_date:
        raise DataValidationError("historical production run resolved_as_of mismatch")
    if manifest.get("as_of", signal_date) != signal_date:
        raise DataValidationError("historical shadow manifest date mismatch")
    _identifier(manifest.get("shadow_run_id"), "shadow_run_id")
    stages = run.get("stages")
    if not isinstance(stages, list) or any(not isinstance(stage, dict) for stage in stages):
        raise DataValidationError("historical production run has invalid stages")
    matching = [stage for stage in stages if stage.get("name") == "shadow_prediction"]
    if len(matching) != 1:
        raise DataValidationError("historical source requires exactly one shadow_prediction stage")
    stage = matching[0]
    result = stage.get("result")
    if (
        stage.get("status") != "success"
        or not isinstance(result, dict)
        or result.get("name") != "shadow_prediction"
        or result.get("status") != "success"
    ):
        raise DataValidationError("historical shadow publication stage/result is not successful")
    metrics = result.get("metrics")
    if not isinstance(metrics, dict) or metrics.get("shadow_run_id") != manifest["shadow_run_id"]:
        raise DataValidationError("historical publication shadow_run_id mismatch")
    if (
        type(manifest.get("prediction_rows")) is not int
        or metrics.get("prediction_rows") != manifest["prediction_rows"]
    ):
        raise DataValidationError("historical publication prediction_rows mismatch")
    require_publication_hashes(result, directory=directory, reports_root=reports_root)
    return result


def require_publication_hashes(
    result: dict[str, Any],
    *,
    directory: Path,
    reports_root: Path,
) -> None:
    """Require this exact bundle's two independent physical publication bindings."""

    hashes = result.get("artifact_hashes")
    paths = result.get("artifact_paths")
    if not isinstance(hashes, dict) or not isinstance(paths, list):
        raise DataValidationError("historical shadow publication lacks artifact hash bindings")
    for name in ("manifest.json", "predictions.parquet"):
        target = directory / name
        _require_contained(target, reports_root)
        resolved = target.resolve()
        references = [p for p in paths if _recorded_path(p, reports_root) == resolved]
        bindings = [
            digest for p, digest in hashes.items() if _recorded_path(p, reports_root) == resolved
        ]
        if len(references) != 1 or len(bindings) != 1:
            raise DataValidationError(
                f"historical shadow requires one own publication hash binding: {target}"
            )
        if bindings[0] != file_sha256(target):
            raise DataValidationError(f"historical shadow publication hash mismatch: {target}")


def validate_historical_sidecar(
    *,
    result: dict[str, Any],
    reports_root: Path,
    directory: Path,
    manifest: dict[str, Any],
    base_manifest: dict[str, Any],
    frame: pd.DataFrame,
    qualification_run_id: str | None = None,
) -> None:
    """A base publication never authorizes unbound retrained/qualification bytes."""

    require_publication_hashes(result, directory=directory, reports_root=reports_root)
    if (
        manifest.get("bundle_kind") != "retrained_challenger_sidecar"
        or manifest.get("production_shadow_run_id") != base_manifest.get("shadow_run_id")
        or manifest.get("universe_hash") != base_manifest.get("universe_hash")
    ):
        raise DataValidationError("historical sidecar production shadow binding mismatch")
    models = manifest.get("models")
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
        raise DataValidationError("historical sidecar requires one model lineage")
    for column in (
        "model_id",
        "model_origin",
        "parent_model_id",
        "training_request_id",
        "training_run_id",
        "validation_run_id",
    ):
        value = _identifier(manifest.get(column), f"sidecar {column}")
        if (
            models[0].get(column) != value
            or column not in frame
            or set(frame[column].astype(str)) != {value}
        ):
            raise DataValidationError(f"historical sidecar {column} lineage mismatch")
    if manifest["model_id"] != directory.name or manifest["model_origin"] != "retrained_challenger":
        raise DataValidationError("historical sidecar model identity mismatch")
    digest = manifest.get("validation_manifest_hash")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise DataValidationError("historical sidecar lacks validation manifest hash")
    # The publication pins these references; validate the referenced evidence's own children.
    from ashare_quant.retraining.validation.schemas import RetrainingValidationManifest
    from ashare_quant.retraining.validation.storage import RetrainingValidationStorage

    validation_id = manifest["validation_run_id"]
    validation_path = reports_root / "retraining_validation" / validation_id / "manifest.json"
    _require_contained(validation_path, reports_root)
    if file_sha256(validation_path) != digest:
        raise DataValidationError("historical sidecar validation manifest hash mismatch")
    try:
        validation = RetrainingValidationManifest.model_validate(
            _read_json(validation_path, "sidecar validation manifest")
        )
    except ValueError as error:
        raise DataValidationError(
            f"invalid historical sidecar validation manifest: {error}"
        ) from error
    if (
        validation.run_id != validation_id
        or validation.model_id != manifest["model_id"]
        or validation.training_run_id != manifest["training_run_id"]
        or validation.feature_hash != manifest.get("feature_hash")
        or validation.qualification_run_id != qualification_run_id
        or validation.qualification_only != (qualification_run_id is not None)
    ):
        raise DataValidationError("historical sidecar validation lineage mismatch")
    RetrainingValidationStorage(reports_root).existing(
        validation_id, validation.validation_identity, validation.model_id
    )
    if qualification_run_id is not None:
        for record in (manifest, models[0]):
            if record.get("qualification_run_id") != qualification_run_id or any(
                record.get(key) is not True
                for key in ("qualification_only", "promotion_forbidden", "trading_forbidden")
            ):
                raise DataValidationError("historical qualification sidecar isolation mismatch")
        if (
            "qualification_run_id" not in frame
            or set(frame["qualification_run_id"].astype(str)) != {qualification_run_id}
            or "qualification_only" not in frame
            or not frame["qualification_only"].eq(True).all()
        ):
            raise DataValidationError("historical qualification sidecar row isolation mismatch")


def _identifier(value: object, description: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is None:
        raise DataValidationError(f"invalid historical {description}: expected safe identifier")
    return value


def _require_contained(path: Path, root: Path) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise DataValidationError(f"historical source escapes governed root: {path}") from error
    current = root
    for part in relative.parts:
        current = current / part
        if part == ".." or current.is_symlink():
            raise DataValidationError(f"historical source uses an ambiguous symlink/path: {path}")


def _recorded_path(value: object, reports_root: Path) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    if ".." in path.parts:
        return None
    if path.is_absolute():
        return path.resolve()
    if path.parts[0] == reports_root.name:
        return (reports_root.parent / path).resolve()
    if (
        not reports_root.is_absolute()
        and path.parts[: len(reports_root.parts)] == reports_root.parts
    ):
        return path.resolve()
    return None
