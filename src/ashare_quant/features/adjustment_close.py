"""Explicit one-close permission for the active release's already verified cutoff.

Never move the installation's ordinary effective date. Only the writer may
issue a receipt, and only the current Shanghai close may consume it.
"""

from __future__ import annotations

from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.features.adjustment_release import _parent, _validate_patch
from ashare_quant.features.adjustments import (
    ROOT,
    Record,
    Release,
    active_release,
    authenticated,
    digest,
    document,
    repaired_rows,
    require,
    session_hashes,
    verify_feature_release,
    verify_probe,
)
from ashare_quant.orchestration.lock import (
    configured_production_lock_path,
    production_lock,
    production_snapshot,
)
from ashare_quant.orchestration.publication import guard_publication
from ashare_quant.utils.manifest import (
    atomic_write_json,
    file_sha256,
    manifest_path,
    parquet_artifact_statistics,
    read_manifest,
)

_ZONE = ZoneInfo("Asia/Shanghai")
_POLICY = "verified_unpublished_close_v1"


def _now() -> datetime:
    return datetime.now(_ZONE)


def _check_clock(at: datetime, day: str, ready: str) -> None:
    require(
        at.tzinfo is not None
        and at.astimezone(_ZONE).strftime("%Y%m%d") == day
        and at.astimezone(_ZONE).time() >= max(time(15), time.fromisoformat(ready)),
        "not today's ready Shanghai close",
    )


def _path(release: Release) -> Path:
    folder = release.folder.parent.parent / "close_permits"
    require(not folder.is_symlink(), "redirected close permit directory")
    return folder / f"{release.metadata['through']}.json"


def _scope(release: Release, day: str) -> Record:
    require(day == release.metadata["through"] and day < release.effective, "not release cutoff")
    dates = sorted(release.metadata["sessions"])
    require(len(dates) >= 2 and dates[-1] == day, "missing release anchors")
    return {
        "policy": _POLICY,
        "as_of": day,
        "version": release.version,
        "candidate": release.metadata["candidate"],
        "effective_from": release.effective,
        "anchors": dates[-2:],
    }


def read_close_permit(release: Release, day: str) -> Record:
    """Verify historical provenance without requiring that today still be the issue date."""
    scope = _scope(release, day)
    path = _path(release)
    record = document(path)
    body = dict(record)
    require(body.pop("receipt_sha256", None) == digest(body), "damaged close receipt")
    proposal = record.get("proposal")
    if not isinstance(proposal, dict):
        raise DataValidationError("missing close proposal")
    require(
        record.get("preview_sha256") == digest(proposal)
        and all(proposal.get(k) == v for k, v in scope.items()),
        "invalid close permit scope",
    )
    try:
        _check_clock(datetime.fromisoformat(record["issued_at"]), day, proposal["ready_time"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DataValidationError("invalid close permit time") from exc
    return record


def _unpublished(settings: AppSettings, release: Release, day: str) -> Record:
    from ashare_quant.features.builder import feature_history_start
    from ashare_quant.paper_trading.chronology import preflight, previous_sessions
    from ashare_quant.paper_trading.storage import read_ledger

    scope = _scope(release, day)
    ready = settings.production.market_data_ready_time
    _check_clock(_now(), day, ready)
    require(feature_history_start(day) >= release.metadata["start"], "insufficient close history")
    root = settings.paths.processed_data
    require(
        release.folder.resolve() == (root / ROOT / "versions" / release.version).resolve(),
        "alternate close release",
    )
    guard_publication(settings.paths.reports, settings.paths.runs, day)
    directory = root / "features_daily"
    marker = manifest_path(directory)
    require(not directory.is_symlink() and not marker.is_symlink(), "redirected features")
    latest = parquet_artifact_statistics(directory).max_date
    prior = read_manifest(directory)
    if prior is None:
        require(not marker.exists() and not any(directory.rglob("*.parquet")), "unbound features")
    else:
        require(
            latest is not None and prior.get("requested_end_date") == latest and latest < day,
            "close already built or feature history inconsistent",
        )
        verify_feature_release(root, str(latest), prior)
    accounts = {
        p.portfolio_id: settings.paths.paper_trading / p.portfolio_id
        for p in settings.paper_trading.portfolios
    }
    if accounts:
        calendar = previous_sessions(
            settings.paths.parquet_store, day, settings.data.calendar_exchange
        )
        plans = preflight(accounts, day, calendar, rebalance=False)
        require(set(plans) == set(accounts), "close already settled in Paper")
        for account in accounts.values():
            orders = read_ledger(account / "orders.parquet")
            require(
                not (account / "sessions" / day).exists()
                and (orders.empty or not orders.as_of.astype(str).ge(day).any()),
                "existing Paper activity at close",
            )
    return {
        **scope,
        "previous_features": file_sha256(marker) if prior is not None else None,
        "ready_time": ready,
    }


def permit_for_build(settings: AppSettings, release: Release, day: str) -> str:
    """Fail closed if a run, receipt, parent or local date changed after authorization."""
    require(active_release(settings.paths.processed_data) == release, "active version changed")
    record = read_close_permit(release, day)
    require(record["proposal"] == _unpublished(settings, release, day), "close context changed")
    require(datetime.fromisoformat(record["issued_at"]) <= _now(), "future close permit")
    return str(record["receipt_sha256"])


def authorize_close(
    settings: AppSettings, day: str, expected_active: str, *, apply_preview: str | None
) -> Record:
    """Rehearse or issue under the configured lock; no date overrides or implicit approval."""
    runs = settings.paths.runs
    lock = (
        production_snapshot(runs)
        if apply_preview is None
        else production_lock(
            configured_production_lock_path(runs), command="features adjustment-close"
        )
    )
    with lock:
        release = active_release(settings.paths.processed_data)
        if release is None or release.version != expected_active:
            raise DataValidationError("FEATURE_ADJUSTMENT: active version changed")
        proposal = _unpublished(settings, release, day)
        path = _path(release)
        require(not path.exists() and not path.is_symlink(), "existing close permit")
        preview = digest(proposal)
        if apply_preview is not None:
            require(preview == apply_preview, "close preview changed")
        meta = release.metadata
        resolver = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
        require(resolver.mapping_hash == meta["mapping_hash"], "security mapping changed")
        rows, effective, dates = _parent(settings, meta["start"], day, day)
        require(
            effective == release.effective and session_hashes(rows) == meta["sessions"],
            "release parent changed",
        )
        patch = release.patch()
        candidate = authenticated(release.folder / "candidate.json", meta["candidate"])
        _validate_patch(rows, patch, candidate)
        corrected = repaired_rows(rows, patch, day)
        verify_probe(settings, corrected, tuple(dates[-2:]))
        require(active_release(settings.paths.processed_data) == release, "active version changed")
        result = {**proposal, "preview_sha256": preview}
        if apply_preview is None:
            return {**result, "status": "PREVIEW"}
        require(_unpublished(settings, release, day) == proposal, "close context changed")
        at = _now()
        _check_clock(at, day, proposal["ready_time"])
        receipt = {"proposal": proposal, "preview_sha256": preview, "issued_at": at.isoformat()}
        receipt["receipt_sha256"] = digest(receipt)
        require(not path.exists() and not path.is_symlink(), "existing close permit")
        atomic_write_json(path, receipt)
        require(read_close_permit(release, day) == receipt, "close permit read-back failed")
        return {
            **result,
            "status": "AUTHORIZED_CLOSE_ONLY",
            "issued_at": receipt["issued_at"],
            "receipt_sha256": receipt["receipt_sha256"],
            "path": str(path),
        }
