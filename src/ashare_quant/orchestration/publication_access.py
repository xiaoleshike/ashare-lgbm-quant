"""Admission for independent dated report operations and the in-flight production owner."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, time
from functools import wraps
from pathlib import Path
from typing import Any, Protocol, cast
from zoneinfo import ZoneInfo

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration.lock import (
    ProductionLock,
    configured_production_lock_path,
    production_lock,
    production_runs_root,
)
from ashare_quant.orchestration.publication import (
    _find_run_manifest,
    _read_json,
    _was_published,
    check_publication_paths,
    guard_publication,
    validate_production_publication,
)


@dataclass(frozen=True)
class _Access:
    lock: ProductionLock
    root: Path
    day: str
    runs: Path
    run_id: str | None


_active: ContextVar[_Access | None] = ContextVar("dated_report_owner", default=None)
_config: ContextVar[AppSettings | None] = ContextVar("dated_report_settings", default=None)


@contextmanager
def report_settings(settings: AppSettings) -> Iterator[None]:
    """CLI overrides of the output root never override the configured writer lock."""
    token = _config.set(settings)
    try:
        yield
    finally:
        _config.reset(token)


@contextmanager
def report_owner(
    lock: ProductionLock, root: Path, day: str, runs: Path, run_id: str | None = None
) -> Iterator[None]:
    """Scope nested calls to an acquired lock. Only ProductionPipeline supplies a run ID."""
    token = _active.set(_Access(lock, root.absolute(), day, runs, run_id))
    try:
        yield
    finally:
        _active.reset(token)


def _owner(root: Path, day: str) -> _Access | None:
    active = _active.get()
    if active and (active.lock.released or active.root != root.absolute() or active.day != day):
        raise DataValidationError("PUBLICATION_OWNER_MISMATCH")
    return active


def require_report_source(root: Path, day: str) -> None:
    """A running summary may be consumed only by its own locked pipeline."""
    check_publication_paths(root, day)
    owner = _owner(root, day)
    live = owner.run_id if owner else None
    settings = _config.get()
    state_root = settings.paths.paper_trading if settings else root
    validate_production_publication(
        reports_root=root,
        runs_root=owner.runs if owner else production_runs_root(state_root),
        as_of=day,
        expected_run_id=live,
        require_successful_run=live is None,
    )


def _check_stage(active: _Access, operation: str) -> dict[str, Any]:
    stages = {
        "predict": "model_predict",
        "candidates": "strategy_candidates",
        "report": "research_report",
        "explain": "research_explain",
        "decision": "research_decision",
        "observation": "production_observation",
        "paper_daily": "paper_trading_daily",
        "paper_report": "paper_trading_daily",
        "execute": "paper_trading_daily",
        "rebalance": "paper_trading_daily",
        "monitor": "monitoring",
        "performance_observation": "performance_observation",
        "research_agent": "research_agent",
    }
    if active.run_id is None:
        raise DataValidationError("missing production run")
    run = _read_json(_find_run_manifest(active.runs, active.run_id), "active production run")
    if (
        run.get("run_id") != active.run_id
        or run.get("production_run_id") != active.run_id
        or run.get("pipeline_type") != "production_daily"
        or run.get("as_of") != active.day
        or run.get("status") != "running"
        or run.get("current_stage") != stages[operation]
    ):
        raise DataValidationError("PUBLICATION_OWNER_MISMATCH: wrong pipeline stage")
    return run


def require_scheduled_observation(active: _Access, timezone: str) -> None:
    """Do not grant a manual production rerun the timer's catch-up allowance."""
    run = _check_stage(active, "performance_observation")
    invocation = run.get("scheduler_invocation_id")
    error = "qualified observation requires a scheduled production invocation"
    if not isinstance(invocation, str) or not invocation or Path(invocation).name != invocation:
        raise DataValidationError(error)
    path = active.runs / "scheduler" / active.day / f"{invocation}.json"
    if path.is_symlink() or not path.is_file():
        raise DataValidationError(error)
    receipt = _read_json(path, "scheduled observation")
    try:
        trigger = datetime.fromisoformat(receipt["scheduler_trigger_time"])
    except (ValueError, KeyError, TypeError) as exc:
        raise DataValidationError(error) from exc
    local = trigger.astimezone(ZoneInfo(timezone))
    if (
        receipt.get("artifact_name") != "scheduler_invocation"
        or receipt.get("schema_version") != 1
        or receipt.get("invocation_id") != invocation
        or receipt.get("invocation_source") != "systemd_timer"
        or not isinstance(receipt.get("service_execution_id"), str)
        or not receipt["service_execution_id"].strip()
        or receipt.get("command") != "ashare-quant pipeline production"
        or receipt.get("requested_as_of", "") is not None
        or receipt.get("resolved_as_of") != active.day
        or receipt.get("timezone") != timezone
        or receipt.get("status") != "running"
        or receipt.get("skipped") is not False
        or trigger.utcoffset() is None
        or local.strftime("%Y%m%d") != active.day
        or local.weekday() >= 5
        or local.time() < time(19, 30)
        or any(
            run.get(k) != receipt.get(k)
            for k in (
                "scheduler_trigger_time",
                "service_execution_id",
                "invocation_source",
                "timezone",
                "resolved_as_of",
            )
        )
    ):
        raise DataValidationError(error)


def require_paper_source(root: Path, day: str, summary: Path | None) -> None:
    """Never accept a CLI-supplied pending file as proof of production ownership."""
    owner = _owner(root, day)
    if owner and owner.run_id:
        _check_stage(owner, "rebalance")
        pending = root / day / f".production_summary.{owner.run_id}.pending.json"
        if summary != pending or pending.is_symlink():
            raise DataValidationError("PUBLICATION_OWNER_MISMATCH: pending summary")
        payload = _read_json(pending, "pending production summary")
        if payload.get("as_of") != day or payload.get("run_id") != owner.run_id:
            raise DataValidationError("PUBLICATION_OWNER_MISMATCH: pending identity")
        return
    if summary and summary.absolute() != (root / day / "production_summary.json").absolute():
        raise DataValidationError("PUBLICATION_PROTECTED: alternate Paper source")
    require_report_source(root, day)


def _admit(root: Path, day: str, runs: Path, operation: str, summary: Path | None) -> None:
    check_publication_paths(root, day)
    folder = root / day
    formal = folder / "production_summary.json"
    if summary is not None and summary.absolute() != formal.absolute():
        raise DataValidationError("PUBLICATION_PROTECTED: alternate Paper source")
    if operation in {"monitor", "research_agent"}:
        require_report_source(root, day)
        if (folder / "closed_loop").exists():
            raise DataValidationError("PUBLICATION_PROTECTED: sealed optional reports")
        return
    markers = (
        formal,
        folder / "closed_loop",
        folder / "closed_loop_manifest.json",
        root / "shadow_predictions" / day,
        root / "paper_trading_daily" / day,
    )
    if any(p.exists() or p.is_symlink() for p in markers) or any(
        folder.glob(".production_summary.*.pending.json")
    ):
        if operation in {"rebalance", "execute"}:
            require_report_source(root, day)
            if (root / "paper_trading_daily" / day).exists():
                raise DataValidationError("PUBLICATION_PROTECTED: existing Paper day")
        else:
            guard_publication(root, runs, day)
    elif _was_published(runs, day):
        raise DataValidationError("PUBLICATION_INCOMPLETE: prior run with dated outputs")


class _ReportService(Protocol):
    reports_root: Path


def dated_operation[F: Callable[..., object]](operation: str) -> Callable[[F], F]:
    """Protect direct service calls as well as CLI calls; never recursively flock."""

    def decorate(method: F) -> F:
        @wraps(method)
        def protected(self: _ReportService, as_of: str, *args: object, **kwargs: object) -> object:
            root: Path = self.reports_root
            summary = kwargs.get("production_summary_path")
            if summary is not None and not isinstance(summary, Path):
                raise DataValidationError("invalid production summary path")
            active = _owner(root, as_of)
            if active is not None and active.run_id:
                _check_stage(active, operation)
                if operation == "research_agent":
                    require_report_source(root, as_of)
                return method(self, as_of, *args, **kwargs)
            if active is None:
                settings = _config.get() or getattr(self, "settings", None)
                if isinstance(settings, AppSettings):
                    runs = production_runs_root(settings.paths.paper_trading)
                    lock_path = configured_production_lock_path(settings.paths.runs)
                else:
                    # Isolated component API without project settings.
                    runs = production_runs_root(root)
                    lock_path = configured_production_lock_path(runs)
                with (
                    production_lock(lock_path, command=f"dated report: {operation}") as lock,
                    report_owner(lock, root, as_of, runs),
                ):
                    _admit(root, as_of, runs, operation, summary)
                    return method(self, as_of, *args, **kwargs)
            _admit(root, as_of, active.runs, operation, summary)
            return method(self, as_of, *args, **kwargs)

        return cast(F, protected)

    return decorate
