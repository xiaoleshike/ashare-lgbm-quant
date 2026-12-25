"""Single-close, single-horizon permission for a separate comparison, never a label writer."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from ashare_quant.backtest.continuous_source import payload_hash
from ashare_quant.config.settings import AppSettings
from ashare_quant.data.economic_event_sources import publish, validate_envelope
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring import historical_labels
from ashare_quant.monitoring.historical_label_sources import LabelPins, Record
from ashare_quant.monitoring.observation_revision_sources import (
    CONTRACT,
    ZONE,
    local_time,
    reconstruct,
    require,
)
from ashare_quant.orchestration.lock import (
    configured_production_lock_path,
    production_lock,
    production_snapshot,
)
from ashare_quant.orchestration.shadow_qualification import read_qualification_object

KIND = "observation_label_revision_authorization"
ROOT = "research_observation_label_authorizations"
APPROVAL = "AUTHORIZE_ISOLATED_LABEL_COMPARISON"


def _now() -> datetime:
    return datetime.now(ZONE)


def _producer() -> str:
    root = Path(__file__).parent.parent
    extra = (
        "monitoring/observation_label_authorization.py",
        "monitoring/observation_revision_sources.py",
        "monitoring/performance_observation/timing.py",
        "monitoring/performance_observation/admission.py",
        "monitoring/performance_observation/maturity.py",
        "features/adjustment_release.py",
        "orchestration/publication.py",
        "orchestration/publication_seal.py",
        "orchestration/shadow_qualification.py",
        "data/economic_event_sources.py",
        "models/shadow/storage.py",
    )
    return payload_hash(
        {
            "label_sources": historical_labels._producer(),
            **{k: file_sha256(root / k) for k in extra},
        }
    )


def _slot(cfg: AppSettings, day: str, horizon: int) -> Path:
    base = cfg.paths.reports
    path = base / ROOT / day / f"h{horizon}"
    require(
        path.resolve() == base.resolve() / path.relative_to(base), "redirected authorization root"
    )
    return path


def _review(scope: Record, decision: Record) -> Record:
    require(
        set(decision) == {"preview_sha256", "decision", "reviewed_by", "review_reason"}
        and decision["preview_sha256"] == payload_hash(scope)
        and decision["decision"] == APPROVAL
        and all(
            isinstance(decision[k], str) and decision[k].strip()
            for k in ("reviewed_by", "review_reason")
        ),
        "expected a human decision for this exact preview",
    )
    return {
        "contract": CONTRACT,
        "preview_sha256": payload_hash(scope),
        "decision_sha256": payload_hash(decision),
        "producer_sha256": scope["producer_sha256"],
    }


def read_decision(path: Path) -> Record:
    require(path.is_file() and not path.is_symlink(), "invalid decision path")
    return read_qualification_object(path)


def _check(
    path: Path, scope: Record, decision: Record, tail: pd.DataFrame, end: datetime
) -> datetime:
    manifest = validate_envelope(path, KIND)
    require(
        payload_hash(manifest["logical_identity"]) == payload_hash(_review(scope, decision))
        and set(manifest["artifact_hashes"]) == {"scope.json", "decision.json", "tail.parquet"}
        and payload_hash(read_qualification_object(path / "scope.json")) == payload_hash(scope)
        and payload_hash(read_decision(path / "decision.json")) == payload_hash(decision)
        and pd.read_parquet(path / "tail.parquet").equals(tail),
        "authorization reconstruction differs",
    )
    issued = local_time(manifest["locators"]["issued_at"], scope["pins"]["as_of"])
    require(issued >= end, "issued before production completed")
    return issued


def authorize(
    settings: AppSettings,
    config: Path,
    pins: LabelPins,
    horizon: int,
    *,
    decision: Record | None = None,
) -> Record:
    """Preview without writing. A separate operator decision can seal one immutable slot."""
    runs = settings.paths.runs
    lock = (
        production_snapshot(runs)
        if decision is None
        else production_lock(
            configured_production_lock_path(runs), command="monitor label-revision-authorization"
        )
    )
    with lock:
        day = pins.as_of
        local_time(_now().isoformat(), day)
        scope, tail, end = reconstruct(settings, config, pins, horizon)
        scope["producer_sha256"] = _producer()
        issued = local_time(_now().isoformat(), day)
        require(issued >= end, "production not complete")
        digest = payload_hash(scope)
        if decision is None:
            return {
                "status": "PREVIEW",
                "scope": scope,
                "preview_sha256": digest,
                "review_template": {
                    "preview_sha256": digest,
                    "decision": None,
                    "reviewed_by": None,
                    "review_reason": None,
                },
            }
        identity = _review(scope, decision)
        slot = _slot(settings, day, horizon)
        expected = slot / (KIND + "_" + payload_hash(identity)[:24])
        if slot.exists():
            require(
                set(slot.iterdir()) == {expected} and not expected.is_symlink(),
                "another authorization or incomplete slot",
            )

        def verify(folder: Path) -> None:
            require(not (folder / "manifest.json").is_symlink(), "redirected authorization")
            at = _check(folder, scope, decision, tail, end)
            require(at <= local_time(_now().isoformat(), day), "future authorization")

        output = publish(
            slot,
            KIND,
            identity,
            {"issued_at": issued.isoformat()},
            {},
            {"scope.json": scope, "decision.json": decision},
            verify,
            documents={"tail.parquet": tail.to_parquet(index=False)},
        )
        return {
            "status": "AUTHORIZED_ISOLATED_COMPARISON_ONLY",
            "artifact": str(output.resolve()),
            "manifest_sha256": file_sha256(output / "manifest.json"),
            **identity,
        }


def _replay(
    settings: AppSettings,
    config: Path,
    artifact: Path,
    digest: str,
) -> tuple[Record, datetime]:
    path = artifact / "manifest.json"
    base = settings.paths.reports / ROOT
    require(
        artifact.absolute().is_relative_to(base.absolute())
        and artifact.resolve() == artifact.absolute()
        and not path.is_symlink()
        and file_sha256(path) == digest,
        "wrong authorization location or pin",
    )
    manifest = validate_envelope(artifact, KIND)
    require(
        manifest["logical_identity"]["producer_sha256"] == _producer(),
        "unsupported authorization producer",
    )
    saved = read_qualification_object(artifact / "scope.json")
    pins = LabelPins(**saved["pins"])
    scope, tail, end = reconstruct(settings, config, pins, saved["horizon"], artifact)
    scope["producer_sha256"] = _producer()
    slot = _slot(settings, pins.as_of, scope["horizon"])
    require(
        artifact.parent.absolute() == slot.absolute()
        and {p.absolute() for p in slot.iterdir()} == {artifact.absolute()},
        "ambiguous authorization",
    )
    issued = _check(artifact, scope, read_decision(artifact / "decision.json"), tail, end)
    require(file_sha256(path) == digest and issued <= _now(), "changed or future authorization")
    return scope, issued


def validate_authorization(
    settings: AppSettings, config: Path, artifact: Path, digest: str
) -> None:
    """Archive validation is not permission to consume an expired grant."""
    with production_snapshot(settings.paths.runs):
        _replay(settings, config, artifact, digest)


def require_authorization(
    settings: AppSettings,
    config: Path,
    pins: LabelPins,
    horizon: int,
    artifact: Path,
    digest: str,
) -> Record:
    """Require explicit caller intent in addition to a valid archival receipt."""
    with production_snapshot(settings.paths.runs):
        scope, issued = _replay(settings, config, artifact, digest)
        require(
            scope["pins"] == asdict(pins)
            and type(horizon) is int
            and scope["horizon"] == horizon
            and issued <= local_time(_now().isoformat(), pins.as_of),
            "authorization does not cover requested comparison",
        )
        return scope
