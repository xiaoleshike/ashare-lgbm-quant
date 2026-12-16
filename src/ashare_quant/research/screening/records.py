"""One immutable first on-time screening list per session, independent of outcomes."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.orchestration.lock import ProductionLockError, production_lock
from ashare_quant.utils.manifest import atomic_write_json

from .api import utc_now
from .evidence import Evidence
from .storage import _encoded, read_report

type Row = dict[str, Any]
_FAILURES = frozenset(
    {
        "FAILED",
        "UNKNOWN",
        "AUTH",
        "CREDENTIAL",
        "RATE_LIMIT",
        "REFUSED",
        "INCOMPLETE",
        "INVALID",
        "INVALID_RESPONSE",
        "INVALID_REQUEST",
        "MODEL",
        "USAGE",
        "DEADLINE",
        "NOT_PUBLISHED",
        "EXPIRED",
        "PROBE_REQUIRED",
        "PILOT_REQUIRED",
        "WORKER_FAILED",
        "LOCKED",
        "REVIEW_REQUIRED",
        "SOURCE_INVALID",
        "SOURCE_UNAVAILABLE",
        "CALENDAR_INCOMPLETE",
        "LAUNCH_FAILED",
        "SCREEN_REVIEW_REQUIRED",
        "SCREEN_BUDGET_EXCEEDED",
        "SCREEN_CONTEXT_LIMIT",
        "SCREEN_BUDGET_UNAVAILABLE",
        "SCREEN_USAGE_INVALID",
        "SCREEN_RESERVATION_CONFLICT",
    }
)


def _check(valid: bool) -> None:
    if not valid:
        raise DataValidationError("invalid screening day record")


def _path(settings: AppSettings, as_of: str, name: str) -> Path:
    _check(bool(re.fullmatch(r"[0-9]{8}", as_of)))
    date.fromisoformat(as_of)
    root = settings.paths.runs.resolve()
    path = root / "ai_screening" / "daily" / as_of / name
    _check(path.resolve() == path and not path.is_symlink())
    return path


def _empty(day: str, status: str, micro_usd: int | None = None) -> Row:
    _check(micro_usd is None or (type(micro_usd) is int and micro_usd >= 0))
    return {
        "as_of": day,
        "status": status,
        "pool": [],
        "baseline": [],
        "selected": [],
        "intersection": [],
        "added": [],
        "removed": [],
        "micro_usd": micro_usd,
        "outcomes": {},
    }


def _row(report: Row, batch: Evidence, registered: datetime) -> Row:
    completed = datetime.fromisoformat(report["completed_at"])
    expiry = datetime.fromisoformat(batch.expires_at)
    _check(registered.utcoffset() is not None and completed <= registered)
    status = "EXPIRED" if registered >= expiry else report["status"]
    _check(status in {"READY", "EXPIRED", "INSUFFICIENT"})
    order = sorted(batch.codes, key=lambda cid: int(batch.facts[cid]["rank"]))
    pool = [batch.codes[cid] for cid in order]
    baseline = pool[:5]
    selected = []
    if status == "READY":
        selected = [batch.codes[p["candidate_id"]] for p in report["picks"]]
        _check(len(set(selected)) == len(selected) == len(baseline) == 5)
    return {
        **_empty(batch.as_of, status),
        "screen_id": report["screen_id"],
        "production_run_id": batch.run_id,
        "model_id": batch.model_id,
        "horizon": batch.horizon,
        "completed_at": report["completed_at"],
        "registered_at": registered.isoformat(),
        "expires_at": batch.expires_at,
        "batch_hash": batch.digest,
        "report_hash": canonical_payload_hash(report),
        "pool": pool,
        "baseline": baseline,
        "selected": selected,
        "intersection": [code for code in selected if code in baseline],
        "added": [code for code in selected if code not in baseline],
        "removed": [code for code in baseline if code not in selected] if selected else [],
        "micro_usd": report["micro_usd"],
    }


def _seal(row: Row) -> Row:
    return {
        "artifact_name": "screening_day",
        "schema_version": 1,
        "row": row,
        "digest": canonical_payload_hash(row),
    }


def record_report(settings: AppSettings, report: Row, *, now: datetime | None = None) -> None:
    """Called inside the publisher's production lock, never on historical re-reads."""
    batch = Evidence.model_validate(report["batch"])
    day = batch.as_of
    with production_lock(_path(settings, day, "claim.lock"), command="screen day"):
        first = _path(settings, day, "first.json")
        if first.exists():
            return
        registered = now or utc_now()
        # Re-read the exact committed bundle at its generation time. Acquiring the
        # production lock again here would deadlock with the enclosing publisher.
        original = read_report(
            settings.paths.reports,
            settings.research.screening,
            batch,
            report["screen_id"],
            datetime.fromisoformat(report["completed_at"]),
        )
        _check(_encoded(report) == _encoded(original))
        row = _row(original, batch, registered)
        target = first if row["status"] == "READY" else _path(settings, day, "coverage.json")
        if not target.exists():
            atomic_write_json(target, _seal(row))


def record_failure(
    settings: AppSettings, as_of: str, status: str, *, micro_usd: int | None = None
) -> None:
    """Keep the first local failure category. Never store raw exception text."""
    with production_lock(_path(settings, as_of, "claim.lock"), command="screen failure"):
        if _path(settings, as_of, "first.json").exists():
            return
        target = _path(settings, as_of, "failure.json")
        if not target.exists():
            reason = status if status in _FAILURES else "FAILED"
            atomic_write_json(target, _seal(_empty(as_of, reason, micro_usd)))


def read_day(settings: AppSettings, as_of: str, now: datetime) -> tuple[Row, Evidence | None]:
    """Replay the recorded identity only. A broken first selection cannot be replaced."""
    from .service import load_report

    try:
        for name in ("first.json", "coverage.json", "failure.json"):
            path = _path(settings, as_of, name)
            if not path.exists():
                continue
            _check(path.is_file())
            raw = path.read_bytes()
            row = json.loads(raw)["row"]
            _check(row["as_of"] == as_of and raw == _encoded(_seal(row)))
            if name == "failure.json":
                _check(
                    row["status"] in _FAILURES
                    and row == _empty(as_of, row["status"], row["micro_usd"])
                )
                return row, None
            registered = datetime.fromisoformat(row["registered_at"])
            completed = datetime.fromisoformat(row["completed_at"])
            _check(completed <= registered <= now)
            # The display view expires next session. The study uses the status at
            # completion plus the actual registration deadline, never today's status.
            original = load_report(
                settings, as_of, row["production_run_id"], row["screen_id"], now=completed
            )
            batch = Evidence.model_validate(original["batch"])
            checked = _row(original, batch, registered)
            _check((checked["status"] == "READY") == (name == "first.json"))
            _check(_encoded(_seal(checked)) == raw)
            return checked, batch
        return _empty(as_of, "MISSING"), None
    except (
        DataValidationError,
        ProductionLockError,
        KeyError,
        ValueError,
        TypeError,
        OSError,
        OverflowError,
        RecursionError,
    ):
        return _empty(as_of, "SOURCE_UNAVAILABLE"), None
