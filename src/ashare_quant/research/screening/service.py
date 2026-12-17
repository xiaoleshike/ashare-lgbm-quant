"""Isolated worker with immutable input, resumable stages and guarded publication."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.orchestration.lock import (
    configured_production_lock_path,
    production_lock,
)
from ashare_quant.utils.manifest import atomic_write_json

from .api import Client, Payload, Receipt, probe_body, request_body, screen_id, utc_now
from .contract import ResponseViolationError, diagnostic_fields, validate_first, validate_second
from .evidence import Evidence, build_evidence, capture
from .storage import publish, read_report
from .transport import ScreenError

# The src-layout checkout is the only credential origin, independent of --config,
# cwd, output roots, or any environment variable.
PROJECT_ROOT = Path(__file__).resolve().parents[4]


def create_client(settings: AppSettings) -> Client:
    if not (PROJECT_ROOT / "pyproject.toml").is_file():
        raise DataValidationError("SCREEN_PROJECT_ROOT")
    return Client(settings, PROJECT_ROOT)


def _read(path: Path) -> Payload:
    if path.is_symlink():
        raise DataValidationError("redirected screening checkpoint")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DataValidationError("invalid screening checkpoint")
    return value


def _attempts(settings: AppSettings) -> Path:
    return settings.paths.runs / "ai_screening"


def _guard_root(path: Path, root: Path) -> None:
    if path.resolve() != root.resolve() / path.relative_to(root):
        raise DataValidationError("redirected screening directory")


def failure_code(exc: Exception) -> str:
    if isinstance(exc, ScreenError):
        return exc.code
    if isinstance(exc, DataValidationError) and str(exc) in {
        "SCREEN_REVIEW_REQUIRED",
        "SCREEN_PILOT_REQUIRED",
        "SCREEN_BUDGET_EXCEEDED",
        "SCREEN_CONTEXT_LIMIT",
        "SCREEN_BUDGET_UNAVAILABLE",
        "SCREEN_USAGE_INVALID",
        "SCREEN_RESERVATION_CONFLICT",
    }:
        return str(exc)
    if isinstance(exc, DataValidationError):
        if str(exc).startswith("RESEARCH_LOCKBOX_VIOLATION"):
            return "RESEARCH_LOCKBOX_VIOLATION"
        if "SSE trade_cal" in str(exc) or str(exc).startswith("CALENDAR_UNVERIFIED:"):
            return "CALENDAR_INCOMPLETE"
        if "screening source" in str(exc):
            return "SOURCE_INVALID"
        return "INVALID"
    return "UNKNOWN"


def _checked_step(
    work: Path,
    stage: int,
    client: Client,
    body: Payload,
    check: Callable[[Payload], object],
    previous: Receipt | None = None,
    *,
    on_charge_failure: Callable[[str, int], None] | None = None,
    single_attempt: bool = False,
) -> Receipt:
    """A lost reply must never silently cause a second paid call."""
    state = work / f"step_{stage}.json"
    binding = canonical_payload_hash([body, previous.model_dump() if previous else None])
    if state.exists():
        stored = _read(state)
        if stored.get("binding") != binding:
            raise DataValidationError("checkpoint binding changed")
        if stored.get("status") == "COMPLETE":
            receipt = Receipt.model_validate(stored["receipt"])
            receipt.verify(body)
            if stored["digest"] != canonical_payload_hash(receipt.model_dump()):
                raise DataValidationError("checkpoint integrity failure")
            check(receipt.reply.data)
            return receipt
        if stored.get("status") not in {
            "AUTH",
            "CREDENTIAL",
            "RATE_LIMIT",
            "SCREEN_BUDGET_EXCEEDED",
            "SCREEN_BUDGET_UNAVAILABLE",
        }:
            raise ScreenError("UNKNOWN" if stored.get("status") == "PENDING" else "REVIEW_REQUIRED")
        if stage == 0:
            raise ScreenError("PROBE_ALREADY_ATTEMPTED")
    request_id = uuid4().hex
    attempt = work / f"attempt_{request_id}.json"
    record: Payload = {
        "binding": binding,
        "request_id": request_id,
        "started_at": client.now().isoformat(),
    }
    atomic_write_json(state, {**record, "status": "PENDING"})
    atomic_write_json(attempt, {**record, "status": "PENDING"})
    try:
        receipt = client.request(body, request_id, retry=stage != 0 and not single_attempt)
        record.update({"micro_usd": receipt.micro_usd, "response_id": receipt.reply.response_id})
        try:
            check(receipt.reply.data)
        except ResponseViolationError as violation:
            record["failed_check"] = str(violation)
            record["response_hash"] = canonical_payload_hash(receipt.reply.model_dump())
            record["usage"] = receipt.reply.model_dump(exclude={"data"})
            try:
                record["diagnostics"] = diagnostic_fields(stage, receipt.reply.data)
            except ValueError:
                record["diagnostics"] = {"schema_valid": False}
            raise
    except Exception as exc:
        if isinstance(exc, ScreenError) and exc.usage is not None:
            from .budget import charge

            record.update({"micro_usd": charge(exc.usage), "response_id": exc.usage.response_id})
        failed = {**record, "status": failure_code(exc)}
        atomic_write_json(attempt, failed)
        atomic_write_json(state, failed)
        if on_charge_failure is not None and "micro_usd" in record:
            on_charge_failure(
                failure_code(exc), record["micro_usd"] + (previous.micro_usd if previous else 0)
            )
        raise
    result = {
        **record,
        "status": "COMPLETE",
        "receipt": receipt.model_dump(),
        "digest": canonical_payload_hash(receipt.model_dump()),
    }
    atomic_write_json(attempt, result)
    atomic_write_json(state, result)
    return receipt


def _probe_check(data: Payload) -> None:
    if data != {"choice": "beta", "checks": ["beta"]}:
        raise DataValidationError("invalid synthetic response")


def probe(settings: AppSettings, *, client: Client | None = None) -> Receipt:
    """One synthetic request. Any completed probe is read back instead of sent again."""
    work = _attempts(settings) / "probe"
    _guard_root(work, settings.paths.runs)
    with production_lock(work / "claim.lock", command="screen probe"):
        return _checked_step(
            work,
            0,
            client or create_client(settings),
            probe_body(settings.research.screening),
            _probe_check,
        )


def verify_probe(settings: AppSettings) -> None:
    state = _attempts(settings) / "probe" / "step_0.json"
    _guard_root(state, settings.paths.runs)
    if not state.is_file() or (record := _read(state)).get("status") != "COMPLETE":
        raise ScreenError("PROBE_REQUIRED")
    receipt = Receipt.model_validate(record["receipt"])
    receipt.verify(probe_body(settings.research.screening))
    if record.get("digest") != canonical_payload_hash(receipt.model_dump()):
        raise DataValidationError("probe integrity failure")
    _probe_check(receipt.reply.data)


def load_report(
    settings: AppSettings, as_of: str, run_id: str, identity: str, now: datetime | None = None
) -> dict[str, Any]:
    """Status and display never create a worker, attempt, ledger or secret reader."""
    batch = build_evidence(settings, as_of, run_id)
    return read_report(
        settings.paths.reports, settings.research.screening, batch, identity, now or utc_now()
    )


def status(settings: AppSettings, as_of: str, run_id: str, identity: str) -> Payload:
    batch = build_evidence(settings, as_of, run_id)
    if identity != screen_id(settings.research.screening, batch):
        raise DataValidationError("screening source changed")
    if (settings.paths.reports / "ai_screening" / as_of / identity).exists():
        return read_report(
            settings.paths.reports, settings.research.screening, batch, identity, utc_now()
        )
    work = _attempts(settings) / as_of / identity
    _guard_root(work, settings.paths.runs)
    state = "ABSENT"
    for stage in (1, 2):
        if (path := work / f"step_{stage}.json").exists():
            state = _read(path)["status"]
            if state == "COMPLETE":
                state = f"ROUND_{stage}_SAVED"
    return {"screen_id": identity, "status": state}


def _check_time(batch: Evidence, clock: Callable[[], datetime]) -> None:
    now = clock()
    if now < datetime.fromisoformat(batch.published_at):
        raise ScreenError("NOT_PUBLISHED")
    if now >= datetime.fromisoformat(batch.expires_at):
        raise ScreenError("EXPIRED")


def execute(
    settings: AppSettings,
    as_of: str,
    run_id: str,
    *,
    client: Client | None = None,
    expected_id: str | None = None,
    scheduled_batch: Evidence | None = None,
    resume_first: str | None = None,
) -> Payload:
    """Run a single manual or scheduled job. No retry ever calls the production pipeline."""
    from .records import record_failure

    try:
        return _execute(settings, as_of, run_id, client, expected_id, scheduled_batch, resume_first)
    except Exception as exc:
        if settings.research.screening.mode != "disabled":
            try:
                record_failure(settings, as_of, failure_code(exc))
            except (ValueError, OSError, DataValidationError, RuntimeError):
                # The original failure is the actionable state, including lock contention.
                pass
        raise


def _execute(
    settings: AppSettings,
    as_of: str,
    run_id: str,
    client: Client | None,
    expected_id: str | None,
    scheduled_batch: Evidence | None,
    resume_first: str | None,
) -> Payload:
    from .records import record_failure, record_report

    def metered_failure(code: str, micro_usd: int) -> None:
        record_failure(settings, as_of, code, micro_usd=micro_usd)

    options = settings.research.screening
    batch = build_evidence(settings, as_of, run_id)
    identity = screen_id(options, batch)
    if (expected_id is not None and expected_id != identity) or (
        scheduled_batch is not None and scheduled_batch != batch
    ):
        raise DataValidationError("scheduled input changed")
    work = _attempts(settings) / as_of / identity
    final = settings.paths.reports / "ai_screening" / as_of / identity
    _guard_root(work, settings.paths.runs)
    _guard_root(final, settings.paths.reports)
    clock = client.now if client else utc_now
    if final.exists():
        return read_report(settings.paths.reports, options, batch, identity, clock())
    if options.mode == "disabled":
        raise ScreenError("DISABLED")
    with production_lock(work / "claim.lock", command="screen task"):
        if final.exists():
            return read_report(settings.paths.reports, options, batch, identity, clock())
        frozen = work / "batch.json"
        if not frozen.exists():
            atomic_write_json(frozen, batch.model_dump(mode="json"))
        snapshot = Evidence.model_validate(_read(frozen))
        if snapshot != batch:
            raise DataValidationError("invalid frozen evidence")
        if resume_first is not None:
            from .recovery import import_review

            import_review(settings, snapshot, work, resume_first)
        receipts: list[Receipt] = []
        if len(snapshot.codes) >= 5:
            worker = client or create_client(settings)

            def saved(stage: int) -> bool:
                return (work / f"step_{stage}.json").is_file() and (
                    _read(work / f"step_{stage}.json").get("status") == "COMPLETE"
                )

            if not saved(1):
                _check_time(snapshot, clock)
                verify_probe(settings)
            first = _checked_step(
                work,
                1,
                worker,
                request_body(options, snapshot),
                lambda data: validate_first(snapshot, data),
                on_charge_failure=metered_failure,
            )
            receipts.append(first)
            reviews = first.reply.data
            if validate_first(snapshot, reviews):
                if not saved(2):
                    _check_time(snapshot, clock)
                    verify_probe(settings)
                receipts.append(
                    _checked_step(
                        work,
                        2,
                        worker,
                        request_body(options, snapshot, reviews),
                        lambda data: validate_second(snapshot, reviews, data),
                        first,
                        on_charge_failure=metered_failure,
                        single_attempt=resume_first is not None,
                    )
                )
        # Release validity is checked while the writer cannot replace its projection.
        with production_lock(
            configured_production_lock_path(settings.paths.runs), command="screen publish"
        ):
            if capture(settings, as_of, run_id) != snapshot:
                raise DataValidationError("stale production release")
            report = publish(settings.paths.reports, options, snapshot, receipts, clock())
            record_report(settings, report, now=clock())
            return report
