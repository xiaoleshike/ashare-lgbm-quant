"""Short board-only segments with per-session restart and read-back verification."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

from ashare_quant.data.board_feeds import RankingAnomalyError, validate_board_slice
from ashare_quant.data.board_quote_gaps import QUOTES, RANKINGS, board_gap, quote_difference
from ashare_quant.data.datasets import DATASET_SPECS, DatasetSpec, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.research_feeds import checked_days
from ashare_quant.data.research_transport import capture_quote_pages
from ashare_quant.data.source_policy import require_active_datasets
from ashare_quant.utils.manifest import atomic_write_json, file_sha256

BOARD_DATASETS = tuple(k for k, spec in DATASET_SPECS.items() if spec.fetch_mode == "board_day")
LOGGER = logging.getLogger(__name__)


class PartialBoardSegmentError(DataValidationError):
    """All other days verified, but some quotes or rankings are incomplete."""

    def __init__(self, datasets: dict[str, dict[str, int]], gaps: list[dict[str, Any]]) -> None:
        super().__init__(f"{len(gaps)} incomplete board dataset days")
        self.datasets = datasets
        self.gaps = gaps


def _directory(name: str) -> str | None:
    source, _, kind = name.partition("_")
    if source in {"ts", "tdx", "dc"} and kind in {"daily", "member"}:
        return f"{source}_index"
    return None


def _check_segment_paths(root: Path, specs: list[DatasetSpec], days: tuple[str, ...]) -> None:
    # An isolated root may still contain links to a shared calendar or partition.
    base = root.resolve()
    for name in ["trade_cal", *(spec.name for spec in specs)]:
        for month in {day[:6] for day in days}:
            path = base / name / f"year={month[:4]}" / f"month={month[4:]}" / "data.parquet"
            if path.resolve() != path:
                raise DataValidationError(f"redirected board partition: {path}")
        if name != "trade_cal":
            for day in days:
                quarantine = base / "_quarantine" / name / day
                if name in QUOTES | RANKINGS and quarantine.resolve() != quarantine:
                    raise DataValidationError(f"redirected quote quarantine: {quarantine}")
                checkpoint = base / ".board-checkpoints" / name / day
                for child in ("manifest.json", "slice.parquet"):
                    if (checkpoint / child).resolve() != checkpoint / child:
                        raise DataValidationError(f"redirected board checkpoint: {checkpoint}")


def _checkpoint(
    service: DataIngestionService,
    spec: DatasetSpec,
    day: str,
    directory: pd.DataFrame | None,
    execute: bool,
    *,
    isolate: bool = False,
    isolate_conflicts: bool = False,
) -> tuple[pd.DataFrame, bool] | dict[str, Any]:
    root = service.store.root / ".board-checkpoints"
    target = root / spec.name / day
    dependency = _directory(spec.name)
    directory_hash = file_sha256(root / dependency / day / "slice.parquet") if dependency else None
    identity = {
        "contract": "board_slice_v1",
        "dataset": spec.name,
        "day": day,
        "params": spec.params,
        "directory_sha256": directory_hash,
    }
    fetched = not target.exists()
    if fetched:
        quarantine = service.store.root / "_quarantine" / spec.name / day
        if (isolate or isolate_conflicts) and quarantine.exists():
            evidence = board_gap(quarantine, spec, day, directory, directory_hash)
            conflict = "extra_codes" in evidence
            if not (isolate_conflicts if conflict else isolate):
                raise DataValidationError(f"quarantine not enabled for {evidence['contract']}")
            return evidence
        if not execute:
            raise DataValidationError(f"missing checkpoint: {spec.name} {day}")
        if isolate or isolate_conflicts:
            with capture_quote_pages(spec.endpoint) as pages:
                try:
                    frame = service.board_day(spec, day, directory=directory)
                except RankingAnomalyError as exc:
                    if spec.name not in RANKINGS:
                        raise
                    return board_gap(
                        quarantine, spec, day, None, None, capture=(pages, exc.observed)
                    )
            if spec.name == "dc_hot" and frame.empty:
                return board_gap(quarantine, spec, day, None, None, capture=(pages, frame))
            difference = (
                quote_difference(spec, day, frame, directory) if directory is not None else None
            )
            if difference and (isolate_conflicts if "extra_codes" in difference else isolate):
                return board_gap(
                    quarantine, spec, day, directory, directory_hash, capture=(pages, frame)
                )
        else:
            frame = service.board_day(spec, day, directory=directory)
        validate_board_slice(spec, day, frame, directory)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as stage:
            temp = Path(stage)
            frame.to_parquet(temp / "slice.parquet", index=False)
            atomic_write_json(
                temp / "manifest.json", {**identity, "sha256": file_sha256(temp / "slice.parquet")}
            )
            temp.rename(target)
        LOGGER.info("board checkpoint stored dataset=%s day=%s rows=%d", spec.name, day, len(frame))
    path = target / "slice.parquet"
    digest = file_sha256(path)
    if not digest or json.loads((target / "manifest.json").read_text()) != {
        **identity,
        "sha256": digest,
    }:
        raise DataValidationError(f"invalid checkpoint: {spec.name} {day}")
    cached = pd.read_parquet(path)
    validate_board_slice(spec, day, cached, directory)
    return cached, fetched


def _compare(spec: DatasetSpec, expected: pd.DataFrame, actual: pd.DataFrame) -> None:
    # Later sessions in the monthly partition can add columns null on earlier dates.
    keys = list(spec.primary_key)
    try:
        extra = actual.columns.difference(expected.columns)
        if actual[extra].notna().any().any():
            raise DataValidationError(f"{spec.name} unexpected values in additional columns")
        pd.testing.assert_frame_equal(
            expected.sort_values(keys).reset_index(drop=True),
            actual[expected.columns].sort_values(keys).reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    except (KeyError, AssertionError) as exc:
        raise DataValidationError(f"{spec.name} stored segment mismatch") from exc


def backfill_boards(
    service: DataIngestionService,
    names: tuple[str, ...],
    start: str,
    end: str,
    *,
    execute: bool = False,
    quarantine_quote_gaps: bool = False,
    quarantine_ranking_gaps: bool = False,
    quarantine_directory_conflicts: bool = False,
) -> dict[str, dict[str, int]]:
    """Verify by default. Only complete days enter the cache; merge once per segment."""
    if execute:
        require_active_datasets(names)
    days = checked_days(start, end)
    if len(days) > 7 or not names or not set(names).issubset(BOARD_DATASETS):
        raise DataValidationError("require explicit board datasets and 1..7 calendar days")
    ordered = dict.fromkeys(k for name in names for k in (_directory(name), name) if k)
    specs = [get_dataset_spec(k) for k in ordered]
    for spec in specs:
        if spec.first_available_date and start < spec.first_available_date:
            raise DataValidationError(f"{spec.name} starts at {spec.first_available_date}")

    store = service.store
    _check_segment_paths(store.root, specs, days)
    calendar = get_dataset_spec("trade_cal")
    if execute and set(days) - store.present_dates(calendar, start, end):
        if service.init(("trade_cal",), start, end)[0].skipped:
            raise DataValidationError("trade_cal request skipped")
    sessions = service.board_sessions(specs[0], start, end)
    if not sessions:
        raise DataValidationError("no open sessions in board segment")
    directories: dict[tuple[str, str], pd.DataFrame] = {}
    results = {}
    gaps = []
    for spec in specs:
        parts = []
        fetched = 0
        isolate = (quarantine_quote_gaps and spec.name in QUOTES) or (
            quarantine_ranking_gaps and spec.name in RANKINGS
        )
        for day in sessions:
            dependency = _directory(spec.name)
            directory = directories[dependency, day] if dependency else None
            result = _checkpoint(
                service,
                spec,
                day,
                directory,
                execute,
                isolate=isolate,
                isolate_conflicts=quarantine_directory_conflicts and spec.name == "dc_daily",
            )
            if isinstance(result, dict):
                gaps.append(result)
                continue
            frame, new = result
            if spec.name.endswith("_index"):
                directories[spec.name, day] = frame
            parts.append(frame)
            fetched += int(new)
        actual = store.read_dataset(spec, start, end)
        if not parts:
            if not actual.empty:
                raise DataValidationError(f"{spec.name} unexpected rows on quarantined days")
            results[spec.name] = {"sessions": 0, "rows": 0, "fetched": 0}
            continue
        segment = pd.concat(parts, ignore_index=True)
        # Existing rows must agree before any merge. Do not overwrite a different revision.
        if not actual.empty:
            _compare(spec, segment.loc[segment.trade_date.isin(actual.trade_date)], actual)
        if execute and len(actual) != len(segment):
            missing = segment.loc[~segment.trade_date.isin(actual.trade_date)]
            store.write(spec, missing)
            actual = store.read_dataset(spec, start, end)
        _compare(spec, segment, actual)
        results[spec.name] = {"sessions": len(parts), "rows": len(actual), "fetched": fetched}
    if gaps:
        raise PartialBoardSegmentError(results, gaps)
    return results
