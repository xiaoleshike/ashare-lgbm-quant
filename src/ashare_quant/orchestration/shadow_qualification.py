"""Independent, explicitly reviewed qualification of a conflict-day Shadow bundle."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ashare_quant.backtest.continuous_source import file_hash, payload_hash
from ashare_quant.config.settings import AppSettings
from ashare_quant.data.economic_event_sources import publish, validate_envelope
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration import publication_incidents
from ashare_quant.orchestration.lock import production_snapshot
from ashare_quant.orchestration.shadow_publication_evidence import reconstruct

type Record = dict[str, Any]
KIND = "shadow_publication_qualification"
CONTRACT = KIND + "_v1"
_APPROVE = "APPROVE_SHADOW_FOR_OBSERVATION"


class _Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    proposal_hash: str = Field(pattern="^[0-9a-f]{64}$")
    decision: Literal["APPROVE_SHADOW_FOR_OBSERVATION", "REQUIRE_MORE_EVIDENCE", "REJECT_SHADOW"]
    reviewed_by: str = Field(min_length=1)
    review_reason: str = Field(min_length=1)
    acknowledge_dirty_source: bool


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise DataValidationError(f"SHADOW_QUALIFICATION_{code}")


def _unique(pairs: list[tuple[str, object]]) -> Record:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise DataValidationError("SHADOW_QUALIFICATION_INVALID: duplicate JSON key")
    return result


def read_qualification_object(path: Path) -> Record:
    """Apply the same unambiguous JSON rules to supplied and persisted decisions."""
    value = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise DataValidationError("SHADOW_QUALIFICATION_INVALID: expected JSON object")
    return value


def _producer(*, original: bool = False) -> str:
    base = Path(__file__).parents[1]
    files = (
        "orchestration/shadow_qualification.py",
        "orchestration/shadow_publication_evidence.py",
        "orchestration/publication_incidents.py",
        "orchestration/publication.py",
        "orchestration/publication_seal.py",
        "orchestration/lock.py",
        "orchestration/scheduler.py",
        "data/economic_event_sources.py",
        "backtest/continuous_source.py",
        "models/inference.py",
        "models/registry.py",
        "models/feature_lists.py",
        "models/shadow/storage.py",
        "models/shadow/schemas.py",
        "models/shadow/service.py",
        "models/shadow/scoring.py",
        "models/shadow/ensemble.py",
        "monitoring/performance_observation/lineage.py",
        "monitoring/performance_observation/validation.py",
        "monitoring/performance_observation/historical_source.py",
        "monitoring/performance_observation/timing.py",
    )
    digests = {name: file_hash(base / name) for name in files}
    if original:
        # cf501b1: C4 adds a locked reader and an observation-only admission path.
        # The other 19 dependencies must still match the original producer exactly.
        digests[files[0]] = "07f3c961b95ca13cf71f0dba4177a23d08b3614d677ac01682081ee8216e9a34"
        digests["monitoring/performance_observation/validation.py"] = (
            "0a10a06fb597375d3e7ad3c1d458e678359427bc41bf51d07c5a05098ebbb509"
        )
    return payload_hash(digests)


@contextmanager
def _snapshot(settings: AppSettings) -> Iterator[None]:
    try:
        with production_snapshot(settings.paths.runs):
            yield
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
        raise DataValidationError(f"SHADOW_QUALIFICATION_INVALID: {exc}") from exc


def _registry(settings: AppSettings, kind: str) -> Path:
    _require(kind in (KIND, publication_incidents.KIND), "PARENT_KIND")
    path = settings.paths.reports / (kind + "s")
    _require(not path.is_symlink(), "REDIRECTED")
    return path


def _check_path(settings: AppSettings, path: Path, kind: str) -> None:
    _require(
        path.parent.absolute() == _registry(settings, kind).absolute()
        and bool(re.fullmatch(kind + "_[0-9a-f]{24}", path.name))
        and not path.is_symlink()
        and not (path / "manifest.json").is_symlink(),
        "SOURCE_PATH",
    )


def _derive(
    settings: AppSettings,
    parent: Path,
    kind: str,
    pin: str,
    body: Record,
    *,
    producer: str | None = None,
) -> tuple[Record, Record]:
    _check_path(settings, parent, kind)
    _require(file_hash(parent / "manifest.json") == pin, "PARENT_HASH")
    _require(set(body) == {"decisions"} and isinstance(body["decisions"], list), "DECISIONS")
    implementation = _producer()
    if producer is not None and producer != implementation:
        _require(
            producer == "65def8c041b0beea48059fd4fda8964b86c0716c5abbe78c98a5958ca12707c7"
            and producer == _producer(original=True),
            "RECONSTRUCTION_MISMATCH: unsupported qualification producer",
        )
        implementation = producer
    decision = None
    if kind == publication_incidents.KIND:
        _require(not body["decisions"], "PROPOSAL_ONLY")
        # _check_path above confines the incident. All callers already hold the
        # production lock; opening a second shared descriptor deadlocks a writer.
        incident = publication_incidents._validate(settings, parent)
        facts = reconstruct(settings, incident)
        facts.update(
            contract=CONTRACT,
            implementation_hash=implementation,
            incident_id=parent.name,
            incident_manifest_sha256=pin,
            incident_hash=incident["incident_hash"],
        )
        facts["proposal_hash"] = payload_hash(facts)
        status = "PENDING_HUMAN_REVIEW"
    else:
        # Only one review layer. Never recurse through a chain of decisions.
        facts = _verify(settings, parent, proposal_only=True)["proposal.json"]
        _require(len(body["decisions"]) == 1, "ONE_DECISION_REQUIRED")
        signed = _Decision.model_validate(body["decisions"][0])
        _require(signed.proposal_hash == facts["proposal_hash"], "WRONG_PROPOSAL")
        approved = signed.decision == _APPROVE
        _require(
            not approved or not facts["git_dirty"] or signed.acknowledge_dirty_source,
            "DIRTY_SOURCE_ACK_REQUIRED",
        )
        decision = signed.model_dump()
        status = "QUALIFIED_FOR_OBSERVATION_ONLY" if approved else signed.decision
    decision_hash = payload_hash(decision) if decision else None
    logical = dict(
        contract=CONTRACT,
        parent_kind=kind,
        parent_id=parent.name,
        parent_manifest_sha256=pin,
        implementation_hash=implementation,
        proposal_hash=facts["proposal_hash"],
        decision_hash=decision_hash,
    )
    summary = dict(
        signal_date=facts["signal_date"],
        proposal_hash=facts["proposal_hash"],
        decision_hash=decision_hash,
        status=status,
        qualified_for_observation=status == "QUALIFIED_FOR_OBSERVATION_ONLY",
        production_recovery_authorized=False,
        observation_write_authorized=False,
        execution_authorized=False,
        paper_authorized=False,
        promotion_authorized=False,
    )
    blank = dict(
        proposal_hash=facts["proposal_hash"],
        decision=None,
        reviewed_by=None,
        review_reason=None,
        acknowledge_dirty_source=False,
    )
    objects = {
        "proposal.json": facts,
        "summary.json": summary,
        "decisions.json": {"decisions": [decision] if decision else []},
        "review_template.json": {"decisions": [] if decision else [blank]},
    }
    return logical, objects


def _verify(settings: AppSettings, path: Path, *, proposal_only: bool = False) -> Record:
    _require(
        not path.is_symlink() and all(p.is_file() and not p.is_symlink() for p in path.iterdir()),
        "FILES",
    )
    manifest = read_qualification_object(path / "manifest.json")
    _require(
        set(manifest)
        == {
            "schema_version",
            "artifact_type",
            "artifact_id",
            "status",
            "logical_identity",
            "locators",
            "artifact_hashes",
        }
        and type(manifest["schema_version"]) is int
        and manifest == validate_envelope(path, KIND),
        "MANIFEST",
    )
    key = manifest["logical_identity"]
    kind = key["parent_kind"]
    if proposal_only:
        _require(kind == publication_incidents.KIND, "REVIEW_IS_NOT_A_PROPOSAL")
    parent = _registry(settings, kind) / key["parent_id"]
    _require(parent.name == key["parent_id"], "PARENT_ID")
    logical, objects = _derive(
        settings,
        parent,
        kind,
        key["parent_manifest_sha256"],
        read_qualification_object(path / "decisions.json"),
        producer=key["implementation_hash"],
    )
    _require(
        key == logical
        and manifest["locators"] == {}
        and set(manifest["artifact_hashes"]) == set(objects)
        and all(
            payload_hash(read_qualification_object(path / name)) == payload_hash(value)
            for name, value in objects.items()
        ),
        "RECONSTRUCTION_MISMATCH",
    )
    return objects


def approved_shadows_under_lock(settings: AppSettings, pins: tuple[str, ...]) -> dict[str, Record]:
    """Rebuild exact review pins under the caller's production snapshot or writer lock."""
    root = _registry(settings, KIND)
    records: dict[str, Record] = {}
    for pin in pins:
        name, _, digest = pin.partition(":")
        path = root / name
        _require(path.name == name and bool(re.fullmatch("[0-9a-f]{64}", digest)), "INVALID_PIN")
        _check_path(settings, path, KIND)
        _require(file_hash(path / "manifest.json") == digest, "REVIEW_HASH")
        verified = _verify(settings, path)
        summary = verified["summary.json"]
        day = summary["signal_date"]
        _require(summary["qualified_for_observation"] is True, "NOT_APPROVED")
        _require(day not in records, "DUPLICATE_SIGNAL")
        records[day] = dict(
            verified["proposal.json"],
            artifact_id=name,
            review_manifest_sha256=digest,
            decision_hash=summary["decision_hash"],
        )
    # Siblings can veto a selection, never provide one. Check across proposal versions.
    if records:
        for sibling in root.glob(KIND + "_*"):
            _check_path(settings, sibling, KIND)
            key = validate_envelope(sibling, KIND)["logical_identity"]
            if key["parent_kind"] != KIND:
                continue
            day = read_qualification_object(sibling / "proposal.json")["signal_date"]
            if day in records:
                _require(sibling.name == records[day]["artifact_id"], "AMBIGUOUS_REVIEW")
    return records


def _publish(settings: AppSettings, parent: Path, kind: str, pin: str, body: Record) -> Path:
    with _snapshot(settings):
        logical, objects = _derive(settings, parent, kind, pin, body)
        return publish(
            _registry(settings, KIND),
            KIND,
            logical,
            {},
            {},
            objects,
            lambda stage: _verify(settings, stage),
        )


def propose(settings: AppSettings, incident: Path, incident_sha256: str) -> Path:
    """Create an unsigned proposal only from an exact registered incident."""
    return _publish(
        settings, incident, publication_incidents.KIND, incident_sha256, {"decisions": []}
    )


def review(settings: AppSettings, proposal: Path, proposal_sha256: str, body: Record) -> Path:
    """Record one supplied human decision without touching the proposal or production."""
    return _publish(settings, proposal, KIND, proposal_sha256, body)


def validate_qualification(settings: AppSettings, artifact: Path) -> Record:
    """Rebuild from the incident and original sources under the same shared lock."""
    with _snapshot(settings):
        _check_path(settings, artifact, KIND)
        summary: Record = _verify(settings, artifact)["summary.json"]
        return summary
