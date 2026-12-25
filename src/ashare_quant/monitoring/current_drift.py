"""Current feature drift against an immutable deployment monitoring reference."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.drift_metrics import (
    fit_psi_edges,
    ks_statistic,
    population_stability_index,
)
from ashare_quant.models.inference import load_registered_feature_list
from ashare_quant.models.registry import ModelRegistry
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.monitoring.schemas import MonitoringSources
from ashare_quant.utils.manifest import atomic_write_json


def build_current_drift(
    settings: AppSettings,
    sources: MonitoringSources,
    predictions: pd.DataFrame,
    reports_root: Path,
) -> dict[str, Any]:
    """Capture only current frozen prediction keys; never load labels or fit models."""
    frame, features = load_current_sample(settings, sources, predictions)
    return measure_current_drift(
        frame,
        features=features,
        model_id=sources.model_id,
        feature_hash=sources.feature_hash,
        as_of=sources.as_of,
        root=reports_root / "current_drift",
        source_hashes=sources.source_hashes,
    )


def load_current_sample(
    settings: AppSettings, sources: MonitoringSources, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Project the registered features without publishing a reference or measurement."""
    records = [
        r
        for r in ModelRegistry(settings.paths.models).list_models()
        if r.model_id == sources.model_id
    ]
    if len(records) != 1:
        raise DataValidationError("current drift requires one registered model identity")
    features, digest = load_registered_feature_list(Path(records[0].artifact_path), records[0])
    if digest != sources.feature_hash:
        raise DataValidationError("current drift feature identity mismatch")
    files = [
        str(p)
        for p in sorted((settings.paths.processed_data / "features_daily").glob("**/*.parquet"))
    ]
    if not files:
        raise DataValidationError("current drift features missing")
    selected = ", ".join(f'f."{name}"' for name in features)
    with duckdb.connect() as connection:
        connection.register("prediction_keys", predictions[["trade_date", "ts_code"]])
        query = f"""
            SELECT p.trade_date, p.ts_code, f.ts_code AS source_key, {selected}
            FROM prediction_keys p LEFT JOIN read_parquet(?, hive_partitioning=false) f
            ON CAST(f.trade_date AS VARCHAR)=CAST(p.trade_date AS VARCHAR) AND f.ts_code=p.ts_code
            WHERE CAST(p.trade_date AS VARCHAR)=?
            ORDER BY p.ts_code
        """  # noqa: S608 -- registered validated feature identifiers; values parameterized
        frame = connection.execute(query, [files, sources.as_of]).fetch_df()
    if (
        len(frame) != len(predictions)
        or frame.source_key.isna().any()
        or frame.duplicated(["trade_date", "ts_code"]).any()
    ):
        raise DataValidationError("current drift key coverage mismatch")
    return frame.drop(columns="source_key"), features


def measure_current_drift(
    current: pd.DataFrame,
    *,
    features: tuple[str, ...],
    model_id: str,
    feature_hash: str,
    as_of: str,
    root: Path,
    source_hashes: dict[str, str],
) -> dict[str, Any]:
    """Freeze the first deployment measurement, then compare new daily snapshots.

    This is a deployment baseline, not a reconstruction of the training distribution.
    First measurement is WARMUP and does not emit a zero-drift health assertion.
    """
    identity = {"model_id": model_id, "feature_hash": feature_hash, "features": list(features)}
    scope = canonical_payload_hash(identity)
    reference_dir = root / "references" / scope
    current = current.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    if current.empty or set(current.trade_date.astype(str)) != {as_of}:
        raise DataValidationError("current drift requires a nonempty same-session sample")
    if not reference_dir.exists():
        _publish_sample(
            reference_dir, current, {**identity, "as_of": as_of, "sources": source_hashes}
        )
    reference, reference_manifest = _read_sample(reference_dir)
    if any(reference_manifest.get(k) != v for k, v in identity.items()):
        raise DataValidationError("drift reference identity mismatch")
    if str(reference_manifest["as_of"]) > as_of:
        raise DataValidationError("drift reference is later than the measurement")
    current_id = canonical_payload_hash(
        [identity, as_of, json.loads(current.to_json(orient="records")), source_hashes]
    )
    current_dir = root / "measurements" / current_id
    if not current_dir.exists():
        _publish_sample(
            current_dir, current, {**identity, "as_of": as_of, "sources": source_hashes}
        )
    reread, _ = _read_sample(current_dir)
    pd.testing.assert_frame_equal(current, reread, check_dtype=False)
    return {
        **compare_samples(reference, current, features),
        "implementation": "frozen_deployment_reference_v1",
        "status": "WARMUP" if reference_manifest["as_of"] == as_of else "CURRENT",
        "reference_kind": "deployment_monitoring_reference",
        "reference_start_date": reference_manifest["as_of"],
        "reference_end_date": reference_manifest["as_of"],
        "measurement_end_date": as_of,
        "requested_end_date": as_of,
        "feature_hash": feature_hash,
        "manifest_path": str(current_dir / "manifest.json"),
        "manifest_hash": file_sha256(current_dir / "manifest.json"),
        "metric_artifact_hashes": {
            "reference_manifest": file_sha256(reference_dir / "manifest.json"),
            "reference_sample": file_sha256(reference_dir / "sample.parquet"),
            "measurement_sample": file_sha256(current_dir / "sample.parquet"),
        },
    }


def compare_samples(
    reference: pd.DataFrame, current: pd.DataFrame, features: tuple[str, ...]
) -> dict[str, Any]:
    """Use exactly the same deployment statistics for live and retrospective reports."""
    per_feature: list[dict[str, Any]] = []
    for feature in features:
        left = pd.to_numeric(reference[feature], errors="coerce")
        right = pd.to_numeric(current[feature], errors="coerce")
        edges = fit_psi_edges(left, 10)
        per_feature.append(
            {
                "feature": feature,
                "psi": population_stability_index(left, right, edges),
                "ks": ks_statistic(left, right),
                "missing_ratio_delta": float(right.isna().mean() - left.isna().mean()),
            }
        )
    return {
        "metrics": {
            "maximum_feature_psi": max(r["psi"] for r in per_feature),
            "maximum_feature_ks": max(
                (r["ks"] for r in per_feature if r["ks"] is not None), default=None
            ),
            "maximum_missing_ratio_drift": max(abs(r["missing_ratio_delta"]) for r in per_feature),
        },
        "features": per_feature,
    }


def _publish_sample(directory: Path, frame: pd.DataFrame, identity: dict[str, Any]) -> None:
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        frame.to_parquet(stage / "sample.parquet", index=False)
        pd.testing.assert_frame_equal(
            frame, pd.read_parquet(stage / "sample.parquet"), check_dtype=False
        )
        atomic_write_json(
            stage / "manifest.json",
            {
                **identity,
                "schema_version": 1,
                "artifact_name": "monitoring_feature_sample",
                "sample_hash": file_sha256(stage / "sample.parquet"),
            },
        )
        _read_sample(stage)
        os.rename(stage, directory)


def _read_sample(directory: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        if (
            manifest.get("artifact_name") != "monitoring_feature_sample"
            or manifest.get("schema_version") != 1
            or file_sha256(directory / "sample.parquet") != manifest.get("sample_hash")
        ):
            raise DataValidationError("current drift sample integrity failure")
        return pd.read_parquet(directory / "sample.parquet"), manifest
    except (OSError, ValueError) as error:
        raise DataValidationError(f"current drift sample invalid: {directory}") from error
