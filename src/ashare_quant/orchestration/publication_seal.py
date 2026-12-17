"""Verify a dated hard publication against its original closed-loop receipt."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ashare_quant.data.exceptions import DataValidationError

type Record = dict[str, Any]

DAILY_REPORTS = {
    "model_predict": ("predictions.parquet", "ranking.csv", "summary.json", "manifest.json"),
    "strategy_candidates": ("candidates.csv", "candidates_manifest.json"),
    "research_report": ("daily_report.md", "research_summary.json"),
    "research_explain": ("explanations.json", "explanations.md"),
    "research_decision": ("decision.json", "decision_report.md"),
    "publish_production_summary": ("production_summary.json",),
}


class PublicationConflictError(DataValidationError):
    """A seal or one or more of its original physical file bindings failed."""

    def __init__(self, reason: str, differences: list[Record] | None = None) -> None:
        self.differences = differences or []
        super().__init__(f"PUBLICATION_INTEGRITY_CONFLICT: {reason}")


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise PublicationConflictError(detail)


def _stages(payload: Record) -> dict[str, Record]:
    rows = payload.get("stages", [])
    _require(isinstance(rows, list), "invalid stages")
    result: dict[str, Record] = {}
    for row in rows:
        _require(
            isinstance(row, dict)
            and isinstance(row.get("name"), str)
            and row["name"] not in result,
            "invalid or duplicate stage",
        )
        result[row["name"]] = row
    return result


def _check_path(path: Path, root: Path) -> None:
    _require(
        path.resolve() == root.resolve() / path.relative_to(root), f"redirected report: {path}"
    )


def verify_report_seal(
    root: Path, summary: Record, run: Record, *, in_progress: bool = False
) -> None:
    """Old runs without a loop remain readable; a declared seal may never disappear."""
    day = summary["as_of"]
    folder = root / day
    run_id = summary["run_id"]
    path = folder / "closed_loop" / run_id / "manifest.json"
    projection = folder / "closed_loop_manifest.json"
    stages = _stages(run)
    publication = stages.get("publish_closed_loop_manifest")
    # In-process Shadow reads the hard summary before the final receipt is issued.
    if (
        in_progress
        and run.get("status") == "running"
        and publication
        and publication.get("status") == "pending"
        and not path.exists()
    ):
        return
    if publication is None and not (folder / "closed_loop").exists() and not projection.exists():
        return
    _require(
        publication is not None and publication.get("status") == "success", "closed-loop stage"
    )
    _check_path(path, root)
    _check_path(projection, root)
    if not path.is_file() or not projection.is_file():
        raise DataValidationError("PUBLICATION_INCOMPLETE: missing closed-loop receipt")
    try:
        _check_files(root, summary, run, stages, path, projection)
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        raise PublicationConflictError("invalid closed-loop evidence") from exc


def _check_files(
    root: Path,
    summary: Record,
    run: Record,
    stages: dict[str, Record],
    path: Path,
    projection: Path,
) -> None:
    # Shadow imports publication validation during package initialization.
    from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
    from ashare_quant.orchestration.closed_loop import _load_json

    day = summary["as_of"]
    run_id = summary["run_id"]
    sealed = _load_json(path)
    digest = canonical_payload_hash(
        {k: v for k, v in sealed.items() if k not in {"created_at", "closed_loop_id"}}
    )
    publication = stages["publish_closed_loop_manifest"]["result"]
    _require(
        run["pipeline_type"] == "production_daily"
        and run["resolved_as_of"] == day
        and run["production_run_id"] == run_id
        and sealed["artifact_name"] == "production_closed_loop_manifest"
        and sealed["schema_version"] == 1
        and sealed["manifest_written_last"] is True
        and sealed["production_run_id"] == run_id
        and sealed["as_of"] == day
        and publication["metrics"]["closed_loop_id"]
        == sealed["closed_loop_id"]
        == f"closed_loop_{digest[:24]}"
        and publication.get("closed_loop_id", sealed["closed_loop_id"]) == sealed["closed_loop_id"]
        and [Path(p).absolute() for p in publication["artifact_paths"]] == [path.absolute()]
        and _load_json(projection) == sealed,
        "closed-loop identity or projection",
    )
    frozen = _stages(sealed)
    _require(
        set(frozen) == set(stages) - {"publish_closed_loop_manifest"}, "closed-loop stage inventory"
    )
    expected = {
        stage: [root / day / name for name in names] for stage, names in DAILY_REPORTS.items()
    }
    candidate_stage = "strategy_candidates"
    version = frozen[candidate_stage]["metrics"].get("candidate_files_version", 1)
    _require(
        version in (1, 2)
        and version
        == stages[candidate_stage]["result"]["metrics"].get("candidate_files_version", 1),
        "candidate inventory version",
    )
    if version == 2:
        expected[candidate_stage].extend(
            [root / day / "candidate.csv", root / day / "candidates_summary.json"]
        )
    if "production_observation" in stages:
        expected["production_observation"] = [root / "production_observation" / f"{day}.json"]
        _require(
            Path(summary["observation_log_path"]).absolute()
            == expected["production_observation"][0].absolute(),
            "observation reference",
        )
    if "paper_trading_daily" in stages:
        expected["paper_trading_daily"] = [
            root / "paper_trading_daily" / day / name for name in ("report.md", "summary.json")
        ]
    differences = []
    for stage, files in expected.items():
        original = stages[stage]
        bound = frozen[stage]
        _require(original["status"] == bound["status"] == "success", stage)
        refs = bound["artifact_paths"]
        _require(
            refs == original["result"]["artifact_paths"]
            and len(refs) == len(files)
            and set(refs) == set(bound["artifact_hashes"]),
            f"{stage} inventory",
        )
        for file in files:
            _check_path(file, root)
            matches = [p for p in refs if Path(p).absolute() == file.absolute()]
            _require(
                len(matches) == 1
                and (stage == "publish_production_summary" or matches[0] in summary["artifacts"]),
                f"{file.name} lineage",
            )
            pin = bound["artifact_hashes"][matches[0]]
            _require(
                isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin) is not None,
                "invalid digest",
            )
            actual = file_sha256(file) if file.is_file() else None
            if actual != pin:
                differences.append(
                    dict(path=str(file.relative_to(root)), expected=pin, actual=actual)
                )
    if differences:
        raise PublicationConflictError(
            "report SHA256 mismatch: " + ", ".join(d["path"] for d in differences), differences
        )
    alias = root / day / "candidate.csv"
    if alias.exists() or alias.is_symlink():
        _check_path(alias, root)
        _require(
            file_sha256(alias) == file_sha256(root / day / "candidates.csv"),
            "candidate alias mismatch",
        )
