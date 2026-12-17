"""Immutable append-only storage for prospective observations."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import (
    canonical_payload_hash,
    file_sha256,
)
from ashare_quant.monitoring.performance_observation.admission import Reviews, verify_bindings
from ashare_quant.monitoring.performance_observation.label_inputs import (
    UNIVERSE_EVIDENCE_COLUMNS,
    _join_labels,
    _label_hash,
    require_universe_coverage,
)
from ashare_quant.monitoring.performance_observation.lineage import (
    LINEAGE_CONTRACT,
    Lineage,
    merge_model_lineage,
)
from ashare_quant.monitoring.performance_observation.maturity import maturity_dates, open_sessions
from ashare_quant.monitoring.performance_observation.schemas import (
    OBSERVATION_COLUMNS,
    OBSERVATION_KEY,
)
from ashare_quant.monitoring.performance_observation.timing import TimingLedger
from ashare_quant.utils.manifest import atomic_write_json

type DataFrame = pd.DataFrame


def observation_source_identity(manifest: dict[str, Any]) -> str:
    """Keep historical v1/v2 inputs reproducible; bind new per-signal records explicitly."""
    base = canonical_payload_hash(
        {
            key: manifest.get(key)
            for key in (
                "observation_as_of",
                "shadow_prediction_hashes",
                "history_observation_hashes",
                "calendar_hash",
                "label_hash",
                "label_manifest_identity",
                "config_hash",
            )
        }
    )
    if manifest["schema_version"] == 2:
        base = canonical_payload_hash([base, manifest["label_generation"], manifest["coverage"]])
    if "shadow_timing" in manifest:
        base = canonical_payload_hash(
            [base, manifest["shadow_timing"], manifest["metrics_summary"]]
        )
    if "shadow_selection" in manifest:
        base = canonical_payload_hash([base, manifest["shadow_selection"]])
    if "shadow_qualifications" in manifest:
        base = canonical_payload_hash(
            [base, "shadow_admission_v1", manifest["shadow_qualifications"]]
        )
    if "lineage_contract" not in manifest:
        return base
    return canonical_payload_hash(
        [
            base,
            manifest["lineage_contract"],
            manifest["model_lineage"],
            manifest["observation_hash"],
        ]
    )


def _verify_frozen_batch(
    frame: DataFrame, manifest: dict[str, Any], inputs: dict[str, DataFrame]
) -> None:
    labels = inputs["labels"]
    coverage = manifest.get("coverage")
    available = int(frame.label_status.eq("available").sum())
    counts = (
        "total_mature_rows",
        "previously_observed_rows",
        "new_mature_rows",
        "backlog_rows",
        "available_rows",
    )
    if (
        not isinstance(coverage, dict)
        or any(type(coverage.get(k)) is not int or coverage[k] < 0 for k in counts)
        or manifest.get("row_count") != len(frame)
        or manifest.get("available_rows") != available
        or coverage["new_mature_rows"] != len(frame)
        or coverage["available_rows"] != available
        or coverage.get("reason_counts") != frame.label_status.value_counts().to_dict()
        or coverage["total_mature_rows"]
        != (coverage["previously_observed_rows"] + len(frame) + coverage["backlog_rows"])
    ):
        raise DataValidationError("observation coverage reconciliation failed")
    cutoff = manifest["observation_as_of"]
    if manifest.get("maturity_through") != cutoff or not frame.observation_as_of.eq(cutoff).all():
        raise DataValidationError("observation maturity cutoff mismatch")
    if _label_hash(labels) != manifest.get("label_hash"):
        raise DataValidationError("frozen observation label hash mismatch")
    if set(labels[["trade_date", "ts_code", "horizon"]].itertuples(index=False, name=None)) != set(
        frame[["signal_date", "ts_code", "horizon"]].itertuples(index=False, name=None)
    ):
        raise DataValidationError("frozen observation label population mismatch")
    if frame.empty:
        return
    sessions = open_sessions(inputs["trade_cal"])
    if sessions[-1] > cutoff:
        raise DataValidationError("frozen calendar exceeds observation cutoff")
    # Verify the original join against only this sealed batch, never live labels or prices.
    candidates = frame.drop(
        columns=[
            "observation_id",
            "observation_as_of",
            "entry_date",
            "exit_date",
            "future_excess_ret",
            "label_status",
        ]
    ).copy()
    for (day, horizon), rows in frame.groupby(["signal_date", "horizon"]):
        entry, exit_date = maturity_dates(sessions, str(day), int(str(horizon)))
        candidates.loc[rows.index, "expected_entry_date"] = entry
        candidates.loc[rows.index, "expected_exit_date"] = exit_date
    require_universe_coverage(candidates, inputs["universe"])
    rebuilt = _join_labels(candidates, labels, cutoff)
    if logical_observation_hash(rebuilt) != manifest["observation_hash"]:
        raise DataValidationError("observation differs from frozen labels or maturity")


LINEAGE_COLUMNS: tuple[str, ...] = (
    "model_origin",
    "parent_model_id",
    "training_request_id",
    "training_run_id",
    "validation_run_id",
    "qualification_run_id",
    "qualification_only",
)
PRE_QUALIFICATION_COLUMNS: tuple[str, ...] = tuple(
    column
    for column in OBSERVATION_COLUMNS
    if column not in {"qualification_run_id", "qualification_only"}
)
LEGACY_OBSERVATION_COLUMNS: tuple[str, ...] = tuple(
    column for column in OBSERVATION_COLUMNS if column not in LINEAGE_COLUMNS
)


def source_content_hash(frame: DataFrame) -> str:
    """Hash source values independently of pandas nullable dtype representation."""
    normalized = frame.astype(object).where(frame.notna(), None)
    # Nullable integer columns may return from Parquet as floats. Canonicalize
    # integral numbers without rounding nonintegral financial values.
    records = [
        {
            key: int(value) if isinstance(value, float) and value.is_integer() else value
            for key, value in row.items()
        }
        for row in normalized.to_dict("records")
    ]
    return canonical_payload_hash(records)


def logical_observation_hash(frame: DataFrame) -> str:
    """Hash canonical observation rows in unique-key order."""

    ordered = frame.loc[:, list(OBSERVATION_COLUMNS)].sort_values(
        list(OBSERVATION_KEY), kind="mergesort"
    )
    normalized = ordered.astype(object).where(ordered.notna(), None)
    return canonical_payload_hash(normalized.to_dict("records"))


def observation_content_hash(row: pd.Series) -> str:
    """Hash immutable row content while excluding first-observation timing metadata."""

    payload = {
        column: None if pd.isna(row[column]) else row[column]
        for column in OBSERVATION_COLUMNS
        if column not in {"observation_id", "observation_as_of"}
    }
    return canonical_payload_hash(payload)


def read_observation_artifact(
    output_dir: Path,
    *,
    lineage: Lineage | None = None,
    history_hashes: dict[str, str] | None = None,
    reviews: Reviews | None = None,
) -> tuple[DataFrame, dict[str, Any]] | None:
    """Read and verify one complete observation artifact."""

    parquet_path = output_dir / "observation.parquet"
    manifest_path = output_dir / "manifest.json"
    metrics_path = output_dir / "metrics.json"
    if not parquet_path.is_file() or not manifest_path.is_file() or not metrics_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataValidationError(f"invalid performance observation manifest: {error}") from error
    if not isinstance(manifest, dict):
        raise DataValidationError("performance observation manifest must be an object")
    if (
        type(manifest.get("schema_version")) is not int
        or manifest.get("schema_version") not in {1, 2}
        or manifest.get("artifact_name") != "performance_observation"
    ):
        raise DataValidationError("invalid performance observation artifact identity")
    if manifest["schema_version"] == 1 and any(
        key in manifest for key in ("label_generation", "coverage", "source_file_hashes")
    ):
        raise DataValidationError("invalid observation manifest: downgraded frozen sources")
    if file_sha256(parquet_path) != manifest.get("parquet_file_sha256"):
        raise DataValidationError("performance observation Parquet hash mismatch")
    inputs: dict[str, DataFrame] = {}
    if manifest.get("schema_version") == 2:
        frozen = manifest.get("source_file_hashes")
        if not isinstance(frozen, dict) or "labels" not in frozen:
            raise DataValidationError("observation frozen sources missing")
        generation = manifest.get("label_generation", {})
        if (
            not isinstance(generation, dict)
            or generation.get("contract") != "frozen_keys_cutoff_inputs_v1"
            or not isinstance(generation.get("settings"), dict)
            or generation["settings"].get("delay_unsellable_exit") is not False
            or not isinstance(generation.get("input_hashes"), dict)
        ):
            raise DataValidationError("invalid observation frozen generation contract")
        input_hashes = generation.get("input_hashes", {})
        expected = (
            {"labels"}
            if manifest.get("row_count") == 0
            else {
                "labels",
                "trade_cal",
                "daily",
                "adj_factor",
                "stk_limit",
                "index_daily",
                "universe",
            }
        )
        sources = output_dir / "sources"
        if (
            set(frozen) != expected
            or set(input_hashes) != expected
            or not sources.is_dir()
            or sources.is_symlink()
            or {p.name for p in sources.iterdir()} != {f"{k}.parquet" for k in expected}
        ):
            raise DataValidationError("observation frozen source inventory mismatch")
        for name, digest in frozen.items():
            source = sources / f"{name}.parquet"
            if source.is_symlink() or not source.is_file() or file_sha256(source) != digest:
                raise DataValidationError("observation frozen source hash mismatch")
            data = pd.read_parquet(source)
            if name in {"trade_cal", "labels"}:
                inputs[name] = data
            elif name == "universe":
                inputs[name] = data.filter(items=list(UNIVERSE_EVIDENCE_COLUMNS))
            logical = source_content_hash(data)
            if logical != input_hashes[name]:
                raise DataValidationError("observation frozen source logical hash mismatch")
        if file_sha256(metrics_path) != manifest.get("metrics_file_sha256"):
            raise DataValidationError("observation metrics hash mismatch")
    raw = pd.read_parquet(parquet_path)
    legacy = not set(LINEAGE_COLUMNS[:-2]).issubset(raw.columns)
    pre_qualification = not set(LINEAGE_COLUMNS[-2:]).issubset(raw.columns)
    if legacy:
        missing = sorted(set(LEGACY_OBSERVATION_COLUMNS) - set(raw.columns))
        if missing:
            raise DataValidationError(f"performance observations lack columns: {missing}")
        source_hash = _logical_hash_columns(raw, LEGACY_OBSERVATION_COLUMNS)
    elif pre_qualification:
        missing = sorted(set(PRE_QUALIFICATION_COLUMNS) - set(raw.columns))
        if missing:
            raise DataValidationError(f"performance observations lack columns: {missing}")
        source_hash = _logical_hash_columns(raw, PRE_QUALIFICATION_COLUMNS)
    else:
        source_hash = logical_observation_hash(raw)
    if source_hash != manifest.get("observation_hash"):
        raise DataValidationError("performance observation logical hash mismatch")
    frame = normalize_observation_lineage(raw)
    _validate_frame(frame)
    if manifest["schema_version"] == 2:
        _verify_frozen_batch(frame, manifest, inputs)
    if "lineage_contract" in manifest and manifest["lineage_contract"] != LINEAGE_CONTRACT:
        raise DataValidationError("unsupported observation lineage contract")
    if manifest["schema_version"] == 2 or "lineage_contract" in manifest:
        if manifest.get("source_identity_hash") != observation_source_identity(manifest):
            raise DataValidationError("observation source identity mismatch")
        if history_hashes is not None and manifest["history_observation_hashes"] != history_hashes:
            raise DataValidationError("observation history hash bindings differ")
    if lineage is not None or "lineage_contract" in manifest:
        merge_model_lineage(lineage if lineage is not None else {}, manifest, frame)
    verify_bindings(output_dir.parent.parent, frame, manifest, reviews)
    return frame, manifest


def load_observation_history(
    root: Path,
    *,
    before_or_on: str,
    exclude_date: str | None = None,
    lineage: Lineage | None = None,
    timing: TimingLedger | None = None,
    reviews: Reviews | None = None,
) -> tuple[DataFrame, dict[str, str]]:
    """Load prior immutable batches and reject duplicate append-only identities."""

    frames: list[DataFrame] = []
    hashes: dict[str, str] = {}
    if not root.is_dir():
        return _empty_frame(), hashes
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        if directory.name > before_or_on or directory.name == exclude_date:
            continue
        artifact = read_observation_artifact(
            directory, lineage=lineage, history_hashes=hashes, reviews=reviews
        )
        if artifact is None:
            raise DataValidationError(f"incomplete performance observation artifact: {directory}")
        frame, manifest = artifact
        if manifest.get("observation_as_of") != directory.name:
            raise DataValidationError("observation history cutoff mismatch")
        if timing is not None:
            timing.audit(frame, manifest, complete_history=True)
        frames.append(frame)
        hashes[directory.name] = str(manifest["observation_hash"])
    if not frames:
        return _empty_frame(), hashes
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(list(OBSERVATION_KEY)).any():
        raise DataValidationError("append-only observation history contains duplicate identities")
    return combined.sort_values(list(OBSERVATION_KEY), kind="mergesort"), hashes


def publish_observation_artifact(
    *,
    output_dir: Path,
    observations: DataFrame,
    metrics: dict[str, Any],
    manifest: dict[str, Any],
    source_frames: dict[str, DataFrame] | None = None,
    reviews: Reviews | None = None,
) -> dict[str, Any]:
    """Atomically publish Parquet and metrics, writing manifest last in staging."""

    _validate_frame(observations)
    expected_hash = logical_observation_hash(observations)
    if manifest.get("observation_hash") != expected_hash:
        raise DataValidationError("performance observation manifest hash is invalid")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output_dir.parent, prefix=f".{output_dir.name}."))
    try:
        parquet_path = staging / "observation.parquet"
        observations.to_parquet(parquet_path, index=False)
        reread = pd.read_parquet(parquet_path)
        _validate_frame(reread)
        try:
            pd.testing.assert_frame_equal(
                reread.loc[:, list(OBSERVATION_COLUMNS)],
                observations.reset_index(drop=True),
                check_dtype=False,
                check_exact=True,
            )
        except AssertionError as error:
            raise DataValidationError(
                f"staged performance observations failed reread: {error}"
            ) from error
        source_hashes: dict[str, str] = {}
        if source_frames is not None:
            (staging / "sources").mkdir()
            for name, frame in source_frames.items():
                path = staging / "sources" / f"{name}.parquet"
                frame.to_parquet(path, index=False)
                reread_source = pd.read_parquet(path)
                pd.testing.assert_frame_equal(
                    frame.reset_index(drop=True)
                    .astype(object)
                    .where(frame.reset_index(drop=True).notna(), None),
                    reread_source.astype(object).where(reread_source.notna(), None),
                    check_dtype=False,
                )
                source_hashes[name] = file_sha256(path)
        atomic_write_json(staging / "metrics.json", metrics)
        completed_manifest = {
            **manifest,
            "parquet_file_sha256": file_sha256(parquet_path),
            "metrics_file_sha256": file_sha256(staging / "metrics.json"),
        }
        if source_frames is not None:
            completed_manifest["source_file_hashes"] = source_hashes
        atomic_write_json(staging / "manifest.json", completed_manifest)
        if read_observation_artifact(staging, reviews=reviews) is None:
            raise DataValidationError("staged observation incomplete")
        if output_dir.exists():
            raise DataValidationError(
                f"performance observation output already exists: {output_dir}"
            )
        os.replace(staging, output_dir)
        return completed_manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _validate_frame(frame: DataFrame) -> None:
    missing = sorted(set(OBSERVATION_COLUMNS) - set(frame.columns))
    if missing:
        raise DataValidationError(f"performance observations lack columns: {missing}")
    if frame.duplicated(list(OBSERVATION_KEY)).any():
        raise DataValidationError("performance observation identities are duplicated")
    if frame["observation_id"].duplicated().any():
        raise DataValidationError("performance observation_id is duplicated")


def _empty_frame() -> DataFrame:
    return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))


def normalize_observation_lineage(frame: DataFrame) -> DataFrame:
    """Normalize legacy observations to the explicit model-origin contract."""

    result = frame.copy()
    defaults = (
        result["model_role"]
        .astype(str)
        .map(lambda role: "champion" if role == "champion" else "research_challenger")
    )
    if "model_origin" not in result:
        result["model_origin"] = defaults
    else:
        result["model_origin"] = result["model_origin"].where(
            result["model_origin"].notna() & result["model_origin"].astype(str).ne(""),
            defaults,
        )
    for column in LINEAGE_COLUMNS[1:-1]:
        if column not in result:
            result[column] = ""
        else:
            result[column] = result[column].fillna("").astype(str)
    if "qualification_only" not in result:
        result["qualification_only"] = False
    else:
        result["qualification_only"] = result["qualification_only"].fillna(False).astype(bool)
    return result


def _logical_hash_columns(frame: DataFrame, columns: tuple[str, ...]) -> str:
    ordered = frame.loc[:, list(columns)].sort_values(list(OBSERVATION_KEY), kind="mergesort")
    normalized = ordered.astype(object).where(ordered.notna(), None)
    return canonical_payload_hash(normalized.to_dict("records"))
