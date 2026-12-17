"""Read-only reconciliation of timer invocations, dated publications and soft stages."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.orchestration.lock import (
    production_runs_root,
    production_snapshot,
)
from ashare_quant.orchestration.publication import (
    _find_run_manifest,
    _read_json,
    publication_footprint,
    validate_production_publication,
)
from ashare_quant.orchestration.publication_seal import PublicationConflictError
from ashare_quant.orchestration.scheduler import calendar_flags

type Record = dict[str, Any]
_PRODUCTION = "ashare-quant pipeline production"
_FULL = "ashare-quant pipeline full-update"
# Repository timer templates: AccuracySec=1min and RandomizedDelaySec=2min.
_GRACE = timedelta(minutes=3)
_COMPONENTS = {
    "shadow_prediction",
    "performance_observation",
    "monitoring",
    "retraining_evaluation",
    "research_agent",
    "governance_snapshot",
}


def _date(day: str) -> date:
    if not isinstance(day, str) or not re.fullmatch("[0-9]{8}", day):
        raise ValueError("expected YYYYMMDD")
    return date.fromisoformat(day)


def _inventory(runs: Path, start: str, today: str) -> dict[Path, bytes]:
    # Trigger date may be later than the last requested session (manual backfill).
    return {
        p: p.read_bytes()
        for p in sorted((runs / "scheduler").glob("[0-9]*/*.json"))
        if start <= p.parent.name <= today
    }


def _linked_success(runs: Path, inv: Record, full: bool) -> bool:
    run_id = inv.get("pipeline_run_id")
    attempts = inv.get("attempts")
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id):
        return False
    if not isinstance(attempts, list) or not attempts or not isinstance(attempts[-1], dict):
        return False
    try:
        run = _read_json(_find_run_manifest(runs, run_id), "pipeline run")
    except DataValidationError:
        return False
    return (
        attempts[-1].get("pipeline_run_id") == run_id
        and attempts[-1].get("status") == "success"
        and run.get("run_id") == run_id
        and run.get("status") == "success"
        and run.get("scheduler_invocation_id") == inv["invocation_id"]
        and run.get("pipeline_type")
        == ("scheduled_full_data_update" if full else "production_daily")
        and run.get("as_of") == inv["resolved_as_of"]
        and inv["resolved_as_of"] is not None
        and "--dry-run" not in run.get("command", "")
        and all(
            run.get(k) == inv[k]
            for k in ("scheduler_trigger_time", "invocation_source", "resolved_as_of", "timezone")
        )
    )


def _invocation(path: Path, content: bytes, runs: Path, now: datetime) -> Record | None:
    inv = json.loads(content)
    if (
        not isinstance(inv, dict)
        or inv.get("schema_version") != 1
        or (
            inv.get("artifact_name") != "scheduler_invocation"
            or inv.get("invocation_id") != path.stem
            or inv.get("timezone") != str(now.tzinfo)
        )
    ):
        raise ValueError("invocation identity")
    trigger = datetime.fromisoformat(inv["scheduler_trigger_time"])
    if trigger.utcoffset() is None or trigger > now:
        raise ValueError("invalid trigger time")
    local = trigger.astimezone(now.tzinfo)
    day = local.strftime("%Y%m%d")
    if day != path.parent.name:
        raise ValueError("wrong trigger folder")
    command = inv["command"]
    if command.endswith(" --dry-run") and command.startswith(_PRODUCTION):
        return None
    full = command == _FULL
    requested = inv["requested_as_of"]
    resolved = inv["resolved_as_of"]
    for session in (requested, resolved):
        if session is not None:
            _date(session)
    if not full and command != (
        _PRODUCTION if requested is None else f"{_PRODUCTION} --as-of {requested}"
    ):
        raise ValueError("unexpected command")
    automatic = inv["invocation_source"] == "systemd_timer" and requested is None
    scheduled_slot = automatic and (
        local.weekday() in {2, 6} and local.time() >= time(12)
        if full
        else local.weekday() < 5 and local.time() >= time(19, 30)
    )
    status = inv["status"]
    if status == "running":
        stale = now - trigger > timedelta(hours=12 if full else 3)
        outcome = "STALE_RUNNING" if stale else "RUNNING"
    elif (
        status not in ("success", "skipped", "failed")
        or not inv.get("completed_time")
        or inv["skipped"] is not (status == "skipped")
        or (
            status == "skipped"
            and inv["skipped_reason"] == "already_successful"
            and resolved != day
        )
    ):
        outcome = "UNVERIFIED_INVOCATION"
    elif status == "success" and (
        not _linked_success(runs, inv, full) or (not full and resolved != (requested or day))
    ):
        outcome = "UNVERIFIED_INVOCATION"
    else:
        outcome = status.upper()
    return {
        "invocation_id": path.stem,
        "source": inv["invocation_source"],
        "trigger_day": day,
        "trigger_time": local.isoformat(),
        "resolved_as_of": resolved,
        "target": day if full or automatic else requested or resolved or day,
        "kind": "full_update" if full else "timer" if automatic else "manual",
        "scheduled_slot": scheduled_slot,
        "outcome": outcome,
        "skipped_reason": inv["skipped_reason"],
        "pipeline_run_id": inv["pipeline_run_id"],
        "attempts": [
            {"run_id": a.get("pipeline_run_id"), "status": a.get("status")} for a in inv["attempts"]
        ],
    }


def _publication(root: Path, runs: Path, day: str, expected: bool) -> Record:
    if not publication_footprint(root, day):
        return {"publication_status": "MISSING_PUBLICATION" if expected else "NOT_EXPECTED"}
    try:
        summary = validate_production_publication(reports_root=root, runs_root=runs, as_of=day)
    except PublicationConflictError as exc:
        return {
            "publication_status": "PUBLICATION_INTEGRITY_CONFLICT",
            "differences": exc.differences,
        }
    except DataValidationError:
        return {"publication_status": "PUBLICATION_INCOMPLETE"}
    run_id = summary["run_id"]
    receipt = root / day / "closed_loop" / run_id / "manifest.json"
    if not receipt.is_file():
        return {"publication_status": "LEGACY_UNVERIFIED", "run_id": run_id}
    components: Record = {}
    degraded = False
    for stage in _read_json(receipt, "closed loop")["stages"]:
        if stage["name"] not in _COMPONENTS:
            continue
        metrics = stage["metrics"]
        status = metrics.get("component_status", stage["status"])
        backlog = metrics.get("coverage", {}).get("backlog_rows")
        components[stage["name"]] = {
            "status": stage["status"],
            "component_status": status,
            "backlog_rows": backlog,
        }
        if stage["status"] != "success" or status != "success" or backlog:
            degraded = True
    return {
        "publication_status": "PUBLISHED_DEGRADED" if degraded else "PUBLISHED_COMPLETE",
        "run_id": run_id,
        "components": components,
    }


def _schedule(records: list[Record], *, due: bool, scheduled: bool, full: bool = False) -> str:
    automatic = [i for i in records if i["scheduled_slot"]]
    for state in ("UNVERIFIED_INVOCATION", "SUCCESS", "STALE_RUNNING", "RUNNING", "FAILED"):
        if any(i["outcome"] == state for i in automatic):
            return state
    if not scheduled:
        return "NOT_SCHEDULED"
    if not due:
        return "NOT_DUE"
    if not automatic:
        return "MISSING_INVOCATION"
    if not full and any(i["skipped_reason"] == "already_successful" for i in automatic):
        return "ALREADY_SUCCESSFUL"
    if not full and any(i["skipped_reason"] == "non_trading_day" for i in automatic):
        return "CALENDAR_DISAGREEMENT"
    return "SKIPPED"


def _day(
    settings: AppSettings,
    runs: Path,
    now: datetime,
    session: date,
    flag: bool | None,
    records: dict[str, list[Record]],
) -> Record:
    day = session.strftime("%Y%m%d")
    timer = records.get("timer", [])
    manual = records.get("manual", [])
    weekly = records.get("full_update", [])
    due = now >= datetime.combine(session, time(19, 30), now.tzinfo) + _GRACE
    weekly_due = now >= datetime.combine(session, time(12), now.tzinfo) + _GRACE
    if flag is None:
        schedule = "CALENDAR_UNVERIFIED"
    elif not flag:
        schedule = "NON_TRADING_DAY"
    else:
        schedule = _schedule(timer, due=due, scheduled=True)
    maintenance = _schedule(
        weekly, due=weekly_due, scheduled=session.weekday() in {2, 6}, full=True
    )
    success = {i["pipeline_run_id"] for i in timer + manual if i["outcome"] == "SUCCESS"}
    publication = _publication(
        settings.paths.reports,
        runs,
        day,
        (bool(flag) and due) or bool(success) or schedule == "ALREADY_SUCCESSFUL",
    )
    issues = set()
    if schedule not in {"SUCCESS", "ALREADY_SUCCESSFUL", "NON_TRADING_DAY", "NOT_DUE"}:
        issues.add(schedule)
    if maintenance not in {"NOT_SCHEDULED", "NOT_DUE", "SUCCESS"}:
        issues.add("FULL_UPDATE_" + maintenance)
    if publication["publication_status"] not in {"NOT_EXPECTED", "PUBLISHED_COMPLETE"}:
        issues.add(publication["publication_status"])
    if len(success) > 1:
        issues.add("MULTIPLE_SUCCESSFUL_RUNS")
    if publication.get("run_id") and publication["run_id"] not in success:
        issues.add("PUBLICATION_WITHOUT_LINKED_SUCCESS")
    if flag is False and (success or publication.get("run_id")):
        issues.add("CALENDAR_DISAGREEMENT")
    for item in timer + manual + weekly:
        if item["skipped_reason"] == "non_trading_day" and flag and item["kind"] == "timer":
            issues.add("CALENDAR_DISAGREEMENT")
        if item["outcome"] in {"FAILED", "UNVERIFIED_INVOCATION", "STALE_RUNNING", "RUNNING"}:
            issues.add(item["kind"].upper() + "_" + item["outcome"])
    return {
        "date": day,
        "is_open": flag,
        "schedule_status": schedule,
        "timer_invocations": timer,
        "manual_invocations": manual,
        "full_update_status": maintenance,
        "full_update_invocations": weekly,
        **publication,
        "issues": sorted(issues),
    }


def audit_schedule(
    settings: AppSettings, *, start_date: str, end_date: str, now: datetime | None = None
) -> Record:
    """Audit an inclusive local date window without creating a lock or publishing anything."""
    start, end = _date(start_date), _date(end_date)
    if start > end:
        raise ValueError("start-date must not exceed end-date")
    if now is not None and now.utcoffset() is None:
        raise ValueError("schedule audit requires an aware timestamp")
    if settings.production.timezone != "Asia/Shanghai":
        raise ValueError("audit requires the repository timer timezone Asia/Shanghai")
    local = (now or datetime.now(UTC)).astimezone(ZoneInfo(settings.production.timezone))
    today = local.strftime("%Y%m%d")
    if end_date > today:
        raise ValueError("cannot audit future dates")
    runs = production_runs_root(settings.paths.paper_trading)
    with production_snapshot(settings.paths.runs):
        flags = calendar_flags(
            ParquetDataStore(settings.paths.parquet_store),
            settings.data.calendar_exchange,
            start_date,
            end_date,
        )
        snapshot = _inventory(runs, start_date, today)
        records: dict[str, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
        invalid = []
        for path, content in snapshot.items():
            try:
                item = _invocation(path, content, runs, local)
                if item and start_date <= item["target"] <= end_date:
                    records[item["target"]][item["kind"]].append(item)
            except (KeyError, TypeError, ValueError, AttributeError):
                invalid.append(str(path.relative_to(runs)))
        days = []
        for index in range((end - start).days + 1):
            session = start + timedelta(days=index)
            key = session.strftime("%Y%m%d")
            days.append(_day(settings, runs, local, session, flags.get(key), records[key]))
        # Scheduler receipts are opened and closed outside the production writer lock.
        if snapshot != _inventory(runs, start_date, today):
            raise DataValidationError("scheduler inventory changed during audit")
    return {
        "start_date": start_date,
        "end_date": end_date,
        "checked_at": local.isoformat(),
        "exchange": settings.data.calendar_exchange,
        "timezone": settings.production.timezone,
        "market_data_ready_time": settings.production.market_data_ready_time,
        "invalid_invocations": invalid,
        "issue_days": sum(bool(row["issues"]) for row in days),
        "counts": {
            name: dict(Counter(row[name] for row in days))
            for name in ("schedule_status", "publication_status", "full_update_status")
        },
        "days": days,
    }
