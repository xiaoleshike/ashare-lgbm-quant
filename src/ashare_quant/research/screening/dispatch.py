"""Post-production queue registration. Never launch the worker under the writer lock."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.orchestration.lock import (
    ProductionLockError,
    configured_production_lock_path,
    production_lock,
)
from ashare_quant.orchestration.scheduler import SchedulerResult, resolve_automatic_production_date
from ashare_quant.utils.manifest import atomic_write_json

from .api import screen_id
from .evidence import capture
from .service import _guard_root, failure_code, verify_probe
from .storage import read_report

type Launcher = Callable[[Path, str, str, str], str]


def launch(config_path: Path, as_of: str, run_id: str, identity: str) -> str:
    """Defer importing process startup code until the task has been registered."""
    from .worker import launch as start

    return start(config_path, as_of, run_id, identity)


def _run_id(settings: AppSettings, result: SchedulerResult, as_of: str) -> str:
    run_id = result.pipeline_run_id
    # A scheduler skip has no new run. Read the exact session projection under
    # lock. capture() will check its run ID against the immutable publication.
    if result.status == "skipped" and run_id is None:
        root = settings.paths.reports
        summary = root / as_of / "production_summary.json"
        _guard_root(summary, root)
        run_id = json.loads(summary.read_text(encoding="utf-8"))["run_id"]
    if not isinstance(run_id, str) or not run_id:
        raise DataValidationError("invalid screening source run")
    return run_id


def dispatch(
    settings: AppSettings,
    config_path: Path,
    result: SchedulerResult,
    *,
    dry_run: bool,
    now: datetime | None = None,
    launcher: Launcher = launch,
) -> str:
    """Return the independent dispatch outcome without altering the scheduler result."""
    options = settings.research.screening
    if options.mode != "automatic":
        return "DISABLED"
    if dry_run:
        return "DRY_RUN"
    if result.exit_code != 0 or not (
        result.status == "success"
        or (result.status == "skipped" and result.skipped_reason == "already_successful")
    ):
        return "SKIPPED"
    try:
        instant = now or datetime.now(UTC)
        as_of = result.resolved_as_of
        if instant.utcoffset() is None or as_of != instant.astimezone(
            ZoneInfo(settings.production.timezone)
        ).strftime("%Y%m%d"):
            return "NOT_TODAY"
        paths = settings.paths
        lock = configured_production_lock_path(paths.runs)
        _guard_root(lock, paths.runs)
        with production_lock(lock, command="screen dispatch"):
            decision = resolve_automatic_production_date(
                ParquetDataStore(paths.parquet_store), settings, now=instant
            )
            if decision.status != "run" or decision.resolved_as_of != as_of:
                return "NOT_READY"
            run_id = _run_id(settings, result, as_of)
            batch = capture(settings, as_of, run_id)
            if (
                not datetime.fromisoformat(batch.published_at)
                <= instant
                < datetime.fromisoformat(batch.expires_at)
            ):
                return "NOT_READY"
            identity = screen_id(options, batch)
            final = paths.reports / "ai_screening" / as_of / identity
            _guard_root(final, paths.reports)
            if final.exists():
                read_report(paths.reports, options, batch, identity, instant)
                return "ALREADY_PUBLISHED"
            base = paths.runs / "ai_screening"
            job = base / "queue" / as_of / f"{identity}.json"
            state = job.with_suffix(".dispatch.json")
            work = base / as_of / identity
            for path in (job, state, work):
                _guard_root(path, paths.runs)
            payload = {
                "as_of": as_of,
                "run_id": run_id,
                "screen_id": identity,
                "batch": batch.model_dump(mode="json"),
            }
            if job.exists():
                if json.loads(job.read_text(encoding="utf-8")) != payload:
                    return "INVALID_QUEUE"
                return "ALREADY_QUEUED"
            if work.exists() or state.exists():
                return "REVIEW_REQUIRED"
            verify_probe(settings)
            atomic_write_json(job, payload)
            record = {
                "as_of": as_of,
                "run_id": run_id,
                "screen_id": identity,
                "queued_at": instant.isoformat(),
            }
            atomic_write_json(state, {**record, "status": "QUEUED"})

        try:
            status = launcher(config_path, as_of, run_id, identity)
        except Exception:
            status = "LAUNCH_FAILED"
        _guard_root(state, paths.runs)
        atomic_write_json(state, {**record, "status": status})
        if status in {"LAUNCH_FAILED", "WORKER_FAILED", "PILOT_REQUIRED", "UNKNOWN"}:
            from .records import record_failure

            record_failure(settings, as_of, status)
        return status
    except ProductionLockError:
        return "LOCKED"
    except Exception as exc:
        return failure_code(exc)
