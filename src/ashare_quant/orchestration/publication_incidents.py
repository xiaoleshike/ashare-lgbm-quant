"""Immutable discrepancy reports, never a substitute for a production receipt."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from ashare_quant.backtest.continuous_source import file_hash, payload_hash, read_json
from ashare_quant.config.settings import AppSettings
from ashare_quant.data.economic_event_sources import publish, validate_envelope
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration.lock import production_runs_root, production_snapshot
from ashare_quant.orchestration.publication import _find_run_manifest
from ashare_quant.orchestration.publication_seal import PublicationConflictError, verify_report_seal

KIND = "production_publication_incident"
CONTRACT = KIND + "_v1"
type Record = dict[str, Any]


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise DataValidationError(f"PUBLICATION_INCIDENT_{code}")


def _relative(path: Path, root: Path) -> str:
    _require(path.absolute().is_relative_to(root.absolute()), "OUTSIDE_ROOT")
    relative = path.absolute().relative_to(root.absolute())
    _require(
        ".." not in relative.parts and path.resolve() == root.resolve() / relative, "REDIRECTED"
    )
    return relative.as_posix()


def _bindings(root: Path, receipt: Record) -> list[Record]:
    result = []
    seen = set()
    for stage in receipt["stages"]:
        for name, pin in stage["artifact_hashes"].items():
            path = Path(name)
            rel = _relative(path, root)
            _require(rel not in seen and bool(re.fullmatch("[0-9a-f]{64}", pin)), "INVALID_PIN")
            seen.add(rel)
            actual = file_hash(path) if path.is_file() else None
            result.append(
                dict(
                    path=rel,
                    component=stage["name"],
                    expected_sha256=pin,
                    observed_sha256=actual,
                    status="MATCH"
                    if actual == pin
                    else "MISSING"
                    if actual is None
                    else "MISMATCH",
                )
            )
    return sorted(result, key=lambda row: row["path"])


def _overlap(runs: Path, root: Path, day: str, original: str, changed: set[str]) -> list[Record]:
    # A completed stage that names the same path does not prove who wrote its current bytes.
    by_path = {(root / name).absolute(): name for name in changed}
    overlaps = []
    for path in runs.glob("[0-9]*/*/manifest.json"):
        run = read_json(path)
        if (
            run.get("pipeline_type") != "production_daily"
            or run.get("as_of") != day
            or run.get("run_id") == original
        ):
            continue
        _relative(path, runs)
        run_id = run["run_id"]
        _require(
            path.parent.name == run_id == run["production_run_id"]
            and bool(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", run_id))
            and _find_run_manifest(runs, run_id) == path,
            "RUN_IDENTITY",
        )
        paths = {
            Path(p).absolute()
            for stage in run["stages"]
            if stage["status"] == "success"
            for p in stage["result"].get("artifact_paths", [])
        }
        shared = sorted(by_path[p] for p in paths & by_path.keys())
        if shared:
            overlaps.append(
                dict(
                    run_id=run_id,
                    status=run["status"],
                    run_manifest_sha256=file_hash(path),
                    failed_stages=[
                        stage["name"] for stage in run["stages"] if stage["status"] == "failed"
                    ],
                    shared_changed_paths=shared,
                    writer_attribution="UNKNOWN",
                )
            )
    return sorted(overlaps, key=lambda x: x["run_id"])


def _derive(settings: AppSettings, day: str, run_id: str, pin: str) -> tuple[Record, Record]:
    _require(
        bool(re.fullmatch("[0-9]{8}", day))
        and date.fromisoformat(day).strftime("%Y%m%d") == day
        and bool(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", run_id))
        and bool(re.fullmatch("[0-9a-f]{64}", pin)),
        "ANCHOR_INVALID",
    )
    root = settings.paths.reports
    runs = production_runs_root(settings.paths.paper_trading)
    folder = root / day
    receipt = folder / "closed_loop" / run_id / "manifest.json"
    _relative(receipt, root)
    _require(receipt.is_file() and file_hash(receipt) == pin, "RECEIPT_MISMATCH")
    summary_path = folder / "production_summary.json"
    _relative(summary_path, root)
    summary = read_json(summary_path)
    original = _find_run_manifest(runs, run_id)
    _relative(original, runs)
    run = read_json(original)
    _require(
        summary["artifact_name"] == "production_daily_summary"
        and summary["run_id"] == run["run_id"] == run_id
        and summary["as_of"] == run["as_of"] == day
        and run["status"] == "success",
        "RUN_IDENTITY",
    )
    try:
        verify_report_seal(root, summary, run)
    except PublicationConflictError as exc:
        if not exc.differences:
            raise
    else:
        raise DataValidationError("PUBLICATION_INCIDENT_NO_CONFLICT")

    sealed = read_json(receipt)
    bindings = _bindings(root, sealed)
    affected = {row["component"] for row in bindings if row["status"] != "MATCH"}
    _require("publish_production_summary" not in affected, "SUMMARY_CHANGED")
    changed = {row["path"] for row in bindings if row["status"] != "MATCH"}
    overlaps = _overlap(runs, root, day, run_id, changed)
    alias = folder / "candidate.csv"
    alias_name = _relative(alias, root)
    anchor = dict(
        contract=CONTRACT,
        signal_date=day,
        original_production_run_id=run_id,
        original_receipt_sha256=pin,
    )
    incident = dict(
        **anchor,
        original_closed_loop_id=sealed["closed_loop_id"],
        original_run_manifest_sha256=file_hash(original),
        conflicting_run_ids=[row["run_id"] for row in overlaps],
        affected_components=sorted(affected),
        verified_intact_components=sorted({row["component"] for row in bindings} - affected),
        candidate_alias_pinned=any(row["path"] == alias_name for row in bindings),
        candidate_alias_sha256=file_hash(alias) if alias.is_file() else None,
        bindings_hash=payload_hash(bindings),
        overlap_hash=payload_hash(overlaps),
        execution_authorized=False,
        recovery_authorized=False,
        shadow_qualification_authorized=False,
    )
    incident["incident_hash"] = payload_hash(incident)
    implementation = payload_hash(
        {
            name: file_hash(Path(__file__).with_name(name))
            for name in ("publication_incidents.py", "publication.py", "publication_seal.py")
        }
    )
    logical = dict(
        **anchor, incident_hash=incident["incident_hash"], implementation_hash=implementation
    )
    return logical, {"incident.json": incident, "bindings.json": bindings, "overlap.json": overlaps}


def _validate(settings: AppSettings, artifact: Path) -> Record:
    _require(
        not artifact.is_symlink()
        and all(p.is_file() and not p.is_symlink() for p in artifact.iterdir()),
        "INVALID_FILES",
    )
    manifest = validate_envelope(artifact, KIND)
    key = manifest["logical_identity"]
    logical, objects = _derive(
        settings,
        key["signal_date"],
        key["original_production_run_id"],
        key["original_receipt_sha256"],
    )
    _require(
        logical == key
        and manifest["locators"] == {}
        and set(objects) == set(manifest["artifact_hashes"])
        and all(
            payload_hash(json.loads((artifact / name).read_bytes())) == payload_hash(data)
            for name, data in objects.items()
        ),
        "RECONSTRUCTION_MISMATCH",
    )
    incident: Record = objects["incident.json"]
    return incident


def _registry(settings: AppSettings) -> Path:
    root = settings.paths.reports / "production_publication_incidents"
    _require(not root.is_symlink(), "REDIRECTED")
    return root


def register_incident(
    settings: AppSettings, *, as_of: str, run_id: str, receipt_sha256: str
) -> Path:
    """Register only a pinned, reconstructible discrepancy. Never touch the daily tree."""
    with production_snapshot(settings.paths.runs):
        logical, objects = _derive(settings, as_of, run_id, receipt_sha256)
        return publish(
            _registry(settings),
            KIND,
            logical,
            {},
            {},
            objects,
            lambda path: _validate(settings, path),
        )


def validate_incident(settings: AppSettings, artifact: Path) -> Record:
    """Verify the discrepancy against current evidence, not just its internal file hashes."""
    with production_snapshot(settings.paths.runs):
        _require(artifact.parent.absolute() == _registry(settings).absolute(), "OUTSIDE_REGISTRY")
        return _validate(settings, artifact)
