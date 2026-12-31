"""Freeze and replay incomplete TS quotes and multi-time THS lists for diagnostics only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.backtest.continuous_source import file_hash, payload_hash, read_json
from ashare_quant.config import AppSettings, load_settings
from ashare_quant.data.board_backfill import PartialBoardSegmentError, backfill_boards
from ashare_quant.data.board_feeds import validate_board_slice
from ashare_quant.data.board_quote_gaps import board_gap
from ashare_quant.data.board_rankings import historical_rankings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.economic_event_sources import publish, validate_envelope
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.ingestion import DataIngestionService, build_store
from ashare_quant.data.ranking_time import SHANGHAI
from ashare_quant.data.research_transport import decode_response
from ashare_quant.data.security_coverage import covered_sessions
from ashare_quant.orchestration.lock import production_snapshot

KIND = "board_gap_diagnostics"
FEEDS = ("ts_daily", "ths_hot")


def _scope(cfg: AppSettings, source: Path, start: str, end: str) -> dict[str, Any]:
    """Match every open week against both calendars, checkpoints and monthly partitions."""
    service = DataIngestionService(cfg, build_store(source, cfg))
    canonical = build_store(None, cfg)
    day, last = (datetime.strptime(value, "%Y%m%d").date() for value in (start, end))
    sessions = []
    captures = []
    while day <= last:
        sunday = min(last, day + timedelta(days=6 - day.weekday()))
        lo, hi = day.strftime("%Y%m%d"), sunday.strftime("%Y%m%d")
        day = sunday + timedelta(days=1)
        week = covered_sessions(canonical, lo, hi)
        if not week:
            continue
        if covered_sessions(service.store, lo, hi) != week:
            raise DataValidationError("board calendar mismatch")
        sessions.extend(week)
        try:
            backfill_boards(
                service, FEEDS, lo, hi, quarantine_quote_gaps=True, quarantine_ranking_gaps=True
            )
        except PartialBoardSegmentError as partial:
            captures.extend((g["dataset"], g["trade_date"], g["capture_id"]) for g in partial.gaps)
    if not captures:
        raise DataValidationError("no quarantined sessions in requested period")
    return {"start": start, "end": end, "sessions": sessions, "captures": sorted(captures)}


def _replay(
    source: Path, scope: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, Path]]:
    """All derived rows come from revalidated captures, never a repaired daily partition."""
    quotes, missing, rankings = [], [], []
    files: set[Path] = set()
    seen = set()
    for name, day, digest in scope["captures"]:
        if (
            name not in FEEDS
            or not re.fullmatch(r"[0-9]{8}", day)
            or day not in scope["sessions"]
            or (name, day) in seen
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise DataValidationError("invalid or duplicate diagnostic scope")
        seen.add((name, day))
        folder = source / "_quarantine" / name / day / digest
        if folder.resolve() != folder.absolute() or not folder.is_dir():
            raise DataValidationError("missing or redirected capture")
        if name == "ts_daily":
            path = source / ".board-checkpoints" / "ts_index" / day / "slice.parquet"
            if path.resolve() != path.absolute() or not path.is_file():
                raise DataValidationError("invalid directory evidence")
            marker = read_json(folder / "manifest.json")
            if marker.get("directory_sha256") != file_hash(path):
                raise DataValidationError("unbound TS directory")
            files.add(path)
            directory = pd.read_parquet(path)
            validate_board_slice(get_dataset_spec("ts_index"), day, directory)
            gap = board_gap(folder.parent, get_dataset_spec(name), day, directory, file_hash(path))
            if gap["capture_id"] != digest:
                raise DataValidationError("quote capture mismatch")
            for code in gap["missing_codes"]:
                missing.append((day, code, digest, gap["directory_sha256"]))
            for i, entry in enumerate(marker["pages"]):
                page = decode_response((folder / f"page-{i:03}.json").read_bytes())
                if not page.empty:
                    quotes.append(
                        page.assign(
                            capture_id=digest,
                            page_sha256=entry["sha256"],
                            page_row=range(len(page)),
                            directory_sha256=gap["directory_sha256"],
                        )
                    )
        else:
            cutoff = datetime.strptime(day, "%Y%m%d").replace(hour=19, minute=30, tzinfo=SHANGHAI)
            (study,) = historical_rankings(source, name, day, cutoff=cutoff, depth=20)
            if study.identity["source_sha256"] != digest or not study.section.empty:
                raise DataValidationError("unexpected ranking identity or eligibility")
            rankings.append(study.observations.assign(capture_id=digest))
        files.update(folder.iterdir())

    def table(parts: list[pd.DataFrame]) -> pd.DataFrame:
        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        return frame.assign(source_status="INCOMPLETE", model_authorized=False)

    bars, lists = table(quotes), table(rankings)
    omissions = pd.DataFrame(
        missing, columns=["trade_date", "ts_code", "capture_id", "directory_sha256"]
    )
    summary = {
        "source_status": "INCOMPLETE",
        "model_authorized": False,
        "execution_authorized": False,
        "eligible_sections": 0,
        "diagnostic_cutoff": "19:30 Asia/Shanghai",
        "ranking_depth": 20,
        "sessions_checked": len(scope["sessions"]),
        "days_affected": len({d for _, d in seen}),
        "gap_days": {k: sum(name == k for name, _ in seen) for k in FEEDS},
        "quotes_received": len(bars),
        "quotes_expected": len(bars) + len(omissions),
        "missing_codes": omissions.ts_code.value_counts().to_dict(),
        "ranking_rows": len(lists),
        "ranking_times": len(lists.drop_duplicates(["trade_date", "rank_time"])) if rankings else 0,
        "time_exclusions": lists.time_exclusion.value_counts().to_dict() if rankings else {},
        "quality_exclusions": lists.quality_exclusion.value_counts().to_dict() if rankings else {},
    }
    tables = {
        "quote_observations.parquet": bars,
        "missing_quotes.parquet": omissions,
        "ranking_observations.parquet": lists,
    }
    return summary, tables, {f"sources/{p.relative_to(source)}": p for p in files}


def _identity(
    scope: dict[str, Any], summary: dict[str, Any], files: dict[str, str]
) -> dict[str, Any]:
    return {
        "contract": KIND + "_v1",
        "scope_hash": payload_hash(scope),
        "summary_hash": payload_hash(summary),
        "input_hash": payload_hash(files),
        "model_authorized": False,
        "execution_authorized": False,
    }


def verify(path: Path) -> dict[str, Any]:
    manifest = validate_envelope(path, KIND)
    scope = read_json(path / "scope.json")
    hashes = manifest["artifact_hashes"]
    inputs = {k: v for k, v in hashes.items() if k.startswith("sources/")}
    if manifest["logical_identity"] != _identity(scope, read_json(path / "summary.json"), inputs):
        raise DataValidationError("unbound board diagnostics inputs")
    summary, tables, files = _replay(path / "sources", scope)
    if set(hashes) != {*files, *tables, "summary.json", "scope.json"} or manifest[
        "logical_identity"
    ] != _identity(scope, summary, inputs):
        raise DataValidationError("diagnostic reconstruction mismatch")
    for name, frame in tables.items():
        try:
            expected = pd.read_parquet(BytesIO(frame.to_parquet(index=False)))
            pd.testing.assert_frame_equal(pd.read_parquet(path / name), expected, check_exact=True)
        except AssertionError as exc:
            raise DataValidationError(f"recomputed table mismatch: {name}") from exc
    return summary


def freeze(cfg: AppSettings, source: Path, output: Path, start: str, end: str) -> Path:
    roots = [p.resolve() for p in (cfg.paths.parquet_store, source, output)]
    if output.absolute() != output.resolve() or any(
        a.is_relative_to(b) for i, a in enumerate(roots) for j, b in enumerate(roots) if i != j
    ):
        raise DataValidationError("diagnostics require separate isolated roots")
    with production_snapshot(cfg.paths.runs):
        scope = _scope(cfg, source, start, end)
        summary, tables, files = _replay(source, scope)
        blobs = {name: p.read_bytes() for name, p in files.items()}
    identity = _identity(
        scope, summary, {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    )
    # The shared publisher's economic tables coerce non-economic columns to strings.
    # Preserve native board numbers, timestamps and nulls in binary Parquet children.
    blobs.update({name: frame.to_parquet(index=False) for name, frame in tables.items()})
    return publish(
        output,
        KIND,
        identity,
        {},
        {},
        {"scope.json": scope, "summary.json": summary},
        verify,
        blobs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("freeze")
    create.add_argument("--storage-root", type=Path, required=True)
    create.add_argument("--start-date", required=True)
    create.add_argument("--end-date", required=True)
    commands.add_parser("verify").add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        artifact = freeze(
            load_settings("config/default.yaml"),
            args.storage_root,
            Path("reports/board_gap_diagnostics"),
            args.start_date,
            args.end_date,
        )
        print(
            json.dumps(
                {
                    "artifact": str(artifact.resolve()),
                    "manifest_sha256": file_hash(artifact / "manifest.json"),
                }
            )
        )
    else:
        print(json.dumps({"validation": "PASS", "diagnostics": verify(args.artifact)}))
