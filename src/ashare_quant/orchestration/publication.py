"""Validation of completed daily production publications."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration.publication_seal import DAILY_REPORTS, verify_report_seal

REQUIRED_REPORT_ARTIFACTS = (
    "predictions.parquet",
    "ranking.csv",
    "candidates.csv",
    "daily_report.md",
    "research_summary.json",
    "explanations.json",
    "explanations.md",
    "decision.json",
    "decision_report.md",
)


def validate_production_publication(
    *,
    reports_root: Path,
    runs_root: Path,
    as_of: str,
    expected_run_id: str | None = None,
    run_manifest_path: Path | None = None,
    require_successful_run: bool = True,
) -> dict[str, Any]:
    """Return a valid production summary or raise a precise integrity error."""

    summary_path = reports_root / as_of / "production_summary.json"
    summary = _read_json(summary_path, "production summary")
    if summary.get("artifact_name") != "production_daily_summary":
        raise DataValidationError(f"invalid production summary identity: {summary_path}")
    if summary.get("as_of") != as_of:
        raise DataValidationError(
            f"production summary date mismatch: expected={as_of} actual={summary.get('as_of')}"
        )
    run_id = summary.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise DataValidationError("production summary has no run_id")
    if expected_run_id is not None and run_id != expected_run_id:
        raise DataValidationError(
            f"production summary run_id mismatch: expected={expected_run_id} actual={run_id}"
        )

    manifest_path = run_manifest_path or _find_run_manifest(runs_root, run_id)
    manifest = _read_json(manifest_path, "production run manifest")
    if manifest.get("run_id") != run_id:
        raise DataValidationError(f"run manifest identity does not match summary: {manifest_path}")
    if manifest.get("as_of") != as_of:
        raise DataValidationError(f"run manifest date does not match summary: {manifest_path}")
    if require_successful_run and manifest.get("status") != "success":
        raise DataValidationError(
            f"production run is not successful: run_id={run_id} status={manifest.get('status')}"
        )

    report_dir = reports_root / as_of
    missing = [
        str(report_dir / name)
        for name in REQUIRED_REPORT_ARTIFACTS
        if not (report_dir / name).is_file()
    ]
    observation = summary.get("observation_log_path")
    if not isinstance(observation, str) or not Path(observation).is_file():
        missing.append(str(observation or "missing observation_log_path"))
    artifact_paths = summary.get("artifacts")
    if not isinstance(artifact_paths, list) or not artifact_paths:
        raise DataValidationError("production summary has no artifact references")
    missing.extend(
        str(path) for path in artifact_paths if not isinstance(path, str) or not Path(path).exists()
    )
    if missing:
        raise DataValidationError(
            f"PUBLICATION_INCOMPLETE: production publication has missing artifacts: {missing}"
        )
    verify_report_seal(
        reports_root,
        summary,
        manifest,
        in_progress=not require_successful_run and expected_run_id == run_id,
    )
    return summary


def publication_footprint(reports_root: Path, as_of: str) -> bool:
    """Recognize a partial generation even if the formal summary never committed."""
    folder = reports_root / as_of
    paths = [
        *(folder / name for names in DAILY_REPORTS.values() for name in names),
        folder / "candidate.csv",
        folder / "candidates_summary.json",
        folder / "closed_loop",
        folder / "closed_loop_manifest.json",
        reports_root / "production_observation" / f"{as_of}.json",
        reports_root / "paper_trading_daily" / as_of,
        reports_root / "shadow_predictions" / as_of,
    ]
    return (
        folder.is_symlink()
        or any(p.exists() or p.is_symlink() for p in paths)
        or any(folder.glob(".production_summary.*.pending.json"))
    )


def _was_published(runs_root: Path, as_of: str) -> bool:
    # A manual backfill can have a different run folder date. A missing report
    # tree must not authorize creating a second generation over frozen orders.
    for path in runs_root.glob("[0-9]*/*/manifest.json"):
        run = _read_json(path, "pipeline run")
        if (
            run.get("pipeline_type") == "production_daily"
            and run.get("as_of") == as_of
            and (
                run.get("status") == "success"
                or any(
                    stage.get("name") in DAILY_REPORTS and stage.get("status") == "success"
                    for stage in run.get("stages", [])
                )
            )
            and "--dry-run" not in run.get("command", "")
        ):
            return True
    return False


def check_publication_paths(root: Path, day: str) -> None:
    """Reject redirected dated outputs before running any producer, even on a new day."""
    if not re.fullmatch("[0-9]{8}", day):
        raise DataValidationError("as_of must be YYYYMMDD")
    try:
        date.fromisoformat(day)
    except ValueError as exc:
        raise DataValidationError("invalid publication date") from exc
    if (root / day).is_symlink():
        raise DataValidationError("PUBLICATION_PROTECTED: redirected report directory")
    for folder in (
        "production_observation",
        "paper_trading_daily",
        "shadow_predictions",
        "model_monitor",
        "research_agent",
        "governance",
    ):
        parent = root / folder
        target = parent / (f"{day}.json" if folder == "production_observation" else day)
        if parent.is_symlink() or target.is_symlink():
            raise DataValidationError(f"PUBLICATION_PROTECTED: redirected output {target}")


def guard_publication(
    reports_root: Path, runs_root: Path, as_of: str, *, allow_skip: bool = False
) -> bool:
    """Never interpret invalid prior evidence as permission to write a generation."""
    check_publication_paths(reports_root, as_of)
    if not publication_footprint(reports_root, as_of):
        if _was_published(runs_root, as_of):
            raise DataValidationError(f"PUBLICATION_INCOMPLETE: prior successful run for {as_of}")
        return False
    path = reports_root / as_of / "production_summary.json"
    if not path.is_file():
        raise DataValidationError(f"PUBLICATION_INCOMPLETE: partial production output for {as_of}")
    validate_production_publication(reports_root=reports_root, runs_root=runs_root, as_of=as_of)
    if allow_skip:
        return True
    raise DataValidationError(f"PUBLICATION_PROTECTED: production already published for {as_of}")


def _find_run_manifest(runs_root: Path, run_id: str) -> Path:
    matches = sorted(Path(runs_root).glob(f"[0-9]*/{run_id}/manifest.json"))
    if len(matches) != 1:
        raise DataValidationError(
            f"expected one run manifest for run_id={run_id}, found={len(matches)}"
        )
    return matches[0]


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise DataValidationError(f"{description} does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataValidationError(f"cannot read {description}: {path}: {error}") from error
    if not isinstance(payload, dict):
        raise DataValidationError(f"{description} must contain a JSON object: {path}")
    return payload
