"""Explanatory drift context. Never a source for alerts or retraining."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

from ashare_quant.config.settings import AppSettings, FeatureDriftAlertSettings
from ashare_quant.data.exceptions import DataIngestionError, DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.monitoring.current_drift import _read_sample, compare_samples
from ashare_quant.monitoring.rank_drift import is_discrete_rank, rank_diagnostic
from ashare_quant.monitoring.schemas import MonitoringSources
from ashare_quant.orchestration.lock import production_runs_root
from ashare_quant.orchestration.publication import (
    _find_run_manifest,
    validate_production_publication,
)
from ashare_quant.orchestration.session_calendar import calendar_flags

type Record = dict[str, Any]

WINDOW = 20
LOOKBACK = 30
_LOCAL = ZoneInfo("Asia/Shanghai")


def _sessions(settings: AppSettings, day: str) -> list[str]:
    end = datetime.strptime(day, "%Y%m%d")
    flags = calendar_flags(
        ParquetDataStore(settings.paths.parquet_store),
        settings.data.calendar_exchange,
        (end - timedelta(days=90)).strftime("%Y%m%d"),
        day,
    )
    sessions = []
    for offset in range(91):
        date = (end - timedelta(days=offset)).strftime("%Y%m%d")
        if flags.get(date) is None or (offset == 0 and not flags[day]):
            break
        if flags[date]:
            sessions.append(date)
            if len(sessions) == LOOKBACK + 1:
                return sessions
    return []


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise DataValidationError(reason)


def _measurement(
    root: Path, drift: Record, identity: Record, day: str, sources: Record, keys: pd.DataFrame
) -> pd.DataFrame:
    path = Path(drift["manifest_path"])
    _check(
        path.resolve()
        == root.resolve() / "current_drift/measurements" / path.parent.name / "manifest.json"
        and not (path.parent / "sample.parquet").is_symlink()
        and path.name == "manifest.json"
        and file_sha256(path) == drift["manifest_hash"],
        "measurement binding",
    )
    frame, manifest = _read_sample(path.parent)
    _check(
        all(manifest[k] == v for k, v in identity.items())
        and manifest["as_of"] == day
        and manifest["sources"] == sources
        and manifest["sample_hash"] == drift["metric_artifact_hashes"]["measurement_sample"]
        and drift["measurement_end_date"] == day
        and set(frame.trade_date.astype(str)) == {day}
        and not frame.ts_code.duplicated().any()
        and sorted(frame.ts_code) == sorted(keys.ts_code),
        "measurement identity",
    )
    return frame


def _prior(
    root: Path, runs: Path, day: str, following: str, identity: Record, fixed: Record
) -> tuple[pd.DataFrame | None, Record]:
    directory = root / "model_monitor" / day
    path = directory / "manifest.json"
    if not path.is_file():
        return None, {"reason": "NO_MONITOR"}
    # Use the sealed publication validator directly: the active writer owns today's
    # report, not a dated_operation on a previous day.
    summary = validate_production_publication(reports_root=root, runs_root=runs, as_of=day)
    folder = root / day
    receipt = folder / "closed_loop" / summary["run_id"] / "manifest.json"
    if not receipt.is_file():
        return None, {"reason": "UNSEALED"}
    loop = json.loads(receipt.read_bytes())
    (stage,) = [s for s in loop["stages"] if s["name"] == "monitoring"]
    if stage["status"] != "success":
        return None, {"reason": "MONITOR_UNSUCCESSFUL"}
    monitor_hash = file_sha256(path)
    _check(
        path.resolve() == root.resolve() / "model_monitor" / day / "manifest.json"
        and [
            v for k, v in stage["artifact_hashes"].items() if Path(k).absolute() == path.absolute()
        ]
        == [monitor_hash],
        "unbound monitor",
    )
    monitor = json.loads(path.read_bytes())
    _check(
        monitor["artifact_name"] == "production_monitor_manifest"
        and monitor["schema_version"] == 1
        and monitor["as_of"] == day
        and monitor["run_id"] == loop["monitor_run_id"]
        and monitor["model_id"] == summary["model_id"],
        "monitor identity",
    )
    published = datetime.fromisoformat(summary["completed_time"])
    sealed = datetime.fromisoformat(loop["created_at"])
    # Receipt creation time is metadata, not part of the closed-loop ID.
    run = json.loads(_find_run_manifest(runs, summary["run_id"]).read_bytes())
    (monitor_stage,) = [s for s in run["stages"] if s["name"] == "monitoring"]
    _check(monitor_stage["status"] == "success", "monitor stage status")
    completed = datetime.fromisoformat(monitor_stage["end_time"])
    opening = datetime.strptime(following, "%Y%m%d").replace(hour=9, minute=30, tzinfo=_LOCAL)
    if not (
        published <= completed <= sealed < opening
        and published.astimezone(_LOCAL).strftime("%Y%m%d") >= day
    ):
        return None, {"reason": "OUTSIDE_PUBLICATION_WINDOW"}
    if any(monitor[k] != identity[k] for k in ("model_id", "feature_hash")):
        return None, {"reason": "DIFFERENT_SCOPE"}
    drift = monitor["drift_reference"]
    if not drift or drift.get("implementation") != fixed["implementation"]:
        return None, {"reason": "NO_COMPATIBLE_MEASUREMENT"}
    pins = monitor["source_artifact_hashes"]
    sources = {
        key: file_sha256(folder / name)
        for key, name in {
            "production_summary": "production_summary.json",
            "prediction_manifest": "manifest.json",
            "predictions": "predictions.parquet",
            "candidates": "candidates.csv",
            "candidate_manifest": "candidates_manifest.json",
        }.items()
    }
    _check(
        all(pins[k] == v for k, v in sources.items())
        and pins["current_drift_manifest"] == drift["manifest_hash"]
        and drift["status"] in ("CURRENT", "WARMUP")
        and drift["metric_artifact_hashes"]["reference_manifest"]
        == fixed["metric_artifact_hashes"]["reference_manifest"],
        "source or reference changed",
    )
    predictions = pd.read_parquet(folder / "predictions.parquet", columns=["ts_code"])
    frame = _measurement(root, drift, identity, day, sources, predictions)
    return frame, {
        "closed_loop_id": loop["closed_loop_id"],
        "monitor_completed_at": monitor_stage["end_time"],
        "monitor_manifest": monitor_hash,
        "measurement_manifest": drift["manifest_hash"],
    }


def _level(row: Record, limits: FeatureDriftAlertSettings) -> str:
    if row["ks"] is None:
        return "UNAVAILABLE"
    for level in ("critical", "warning"):
        if any(
            value > getattr(limits, f"{name}_{level}")
            for name, value in (
                ("psi", row["psi"]),
                ("ks", row["ks"]),
                ("missing_ratio", abs(row["missing_ratio_delta"])),
            )
        ):
            return level.upper()
    return "NORMAL"


def _interpret(fixed: list[str], rolling: str) -> str:
    if len(fixed) != 3 or "UNAVAILABLE" in (*fixed, rolling):
        return "INDETERMINATE"
    if fixed == ["CRITICAL"] * 3:
        return "PERSISTENT_FIXED_DRIFT"
    if fixed == ["NORMAL", "NORMAL", "CRITICAL"] and rolling == "CRITICAL":
        return "POSSIBLE_SHORT_SHOCK"
    if fixed[-1] != "NORMAL" and rolling == "NORMAL":
        return "FIXED_ONLY"
    if rolling != "NORMAL":
        return "RECENT_SHIFT"
    return "NORMAL"


def _continuous(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    history: dict[str, pd.DataFrame],
    sessions: list[str],
    features: tuple[str, ...],
    limits: FeatureDriftAlertSettings,
) -> list[Record]:
    if not features:
        return []
    pool = pd.concat(history.values(), ignore_index=True)
    rolling = compare_samples(pool, current, features)["features"]
    recent = [history[d] for d in reversed(sessions[1:3]) if d in history]
    fixed = [
        compare_samples(baseline, sample, features)["features"] for sample in (*recent, current)
    ]
    rows = []
    for i, metric in enumerate(rolling):
        levels = [_level(sample[i], limits) for sample in fixed]
        level = _level(metric, limits)
        rows.append(
            {
                **metric,
                "fixed_levels": levels,
                "rolling_level": level,
                "interpretation": _interpret(levels, level),
            }
        )
    return rows


def build_drift_context(
    settings: AppSettings,
    root: Path,
    sources: MonitoringSources,
    predictions: pd.DataFrame,
    drift: Record,
) -> Record:
    """Use only on-time, committed prior samples; bad optional history never clears an alert."""
    bindings: dict[str, Record] = {}
    excluded: dict[str, Record] = {}
    context: Record = {
        "contract": "historical_drift_context_v1",
        "diagnostic_only": True,
        "as_of": sources.as_of,
        "required_sessions": WINDOW,
        "lookback": LOOKBACK,
        "weighting": "stock_session",
        "history": bindings,
        "excluded": excluded,
        "measurement_manifest": drift["manifest_hash"],
        "limits": settings.monitoring.alerts.feature_drift.model_dump(),
    }
    if drift["status"] == "WARMUP":
        return {**context, "status": "WARMUP"}
    day = sources.as_of
    try:
        sessions = _sessions(settings, day)
        if not sessions:
            return {**context, "status": "CALENDAR_UNVERIFIED"}
        context["sessions"] = sessions
        names = [r["feature"] for r in drift["features"]]
        identity = {
            "model_id": sources.model_id,
            "feature_hash": sources.feature_hash,
            "features": names,
        }
        current = _measurement(root, drift, identity, day, sources.source_hashes, predictions)
        reference = root / "current_drift/references" / canonical_payload_hash(identity)
        _check(
            reference.resolve() == root.resolve() / "current_drift/references" / reference.name
            and not any((reference / f).is_symlink() for f in ("manifest.json", "sample.parquet")),
            "redirected reference",
        )
        baseline, meta = _read_sample(reference)
        _check(
            file_sha256(reference / "manifest.json")
            == drift["metric_artifact_hashes"]["reference_manifest"]
            and meta["as_of"] < day,
            "reference mismatch",
        )
        history: dict[str, pd.DataFrame] = {}
        runs = production_runs_root(settings.paths.paper_trading)
        for following, day in zip(sessions[:-1], sessions[1:], strict=True):
            sample, binding = _prior(root, runs, day, following, identity, drift)
            if sample is None:
                excluded[day] = binding
                continue
            bindings[day] = binding
            history[day] = sample
            if len(history) == WINDOW:
                break
        context["rank_diagnostics"] = [
            rank_diagnostic(name, baseline, current, history, WINDOW)
            for name in names
            if is_discrete_rank(name)
        ]
        if len(history) < WINDOW:
            return {**context, "status": "WARMUP"}
        features = tuple(name for name in names if not is_discrete_rank(name))
        rows = _continuous(
            baseline, current, history, sessions, features, settings.monitoring.alerts.feature_drift
        )
        return {**context, "status": "READY", "features": rows}
    except (
        DataIngestionError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        duckdb.Error,
    ) as exc:
        return {
            **context,
            "status": "UNVERIFIED",
            "error_date": day,
            "error_type": type(exc).__name__,
        }
