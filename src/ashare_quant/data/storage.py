"""Partitioned Parquet storage for canonical raw Tushare datasets."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ashare_quant.data import paged_observations as paged
from ashare_quant.data import research_feeds
from ashare_quant.data.bounded_scan import ParquetScan
from ashare_quant.data.datasets import DATASET_SPECS, DatasetSpec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.share_float_observations import (
    BUSINESS_KEY,
    merge_observations,
    prepare_observations,
)
from ashare_quant.data.source_policy import require_active_datasets

type DataFrame = pd.DataFrame
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DatasetStatus:
    """Summarize locally stored dataset state."""

    name: str
    exists: bool
    rows: int
    partitions: int
    min_date: str | None = None
    max_date: str | None = None
    snapshot_updated_at: str | None = None
    snapshot_age_days: int | None = None


class ParquetDataStore:
    """Read and write canonical raw datasets as partitioned Parquet."""

    def __init__(self, root: Path, *, calendar_exchange: str = "SSE") -> None:
        self.root = root
        self.calendar_exchange = calendar_exchange

    def dataset_dir(self, spec: DatasetSpec) -> Path:
        """Return the root directory for one dataset."""

        return self.root / spec.name

    def write(self, spec: DatasetSpec, frame: DataFrame) -> int:
        """Idempotently merge and write a frame into its partition files."""

        require_active_datasets((spec.name,))
        if frame.empty:
            return 0
        if spec.fetch_mode == "paged_options":
            raise DataValidationError("opt_basic requires a complete paginated snapshot")
        if spec.fetch_mode == "paged_events":
            # Direct imports are legacy, never evidence of a successful page chain.
            if paged.CONTRACT in frame.attrs or set(paged.META).intersection(frame):
                raise DataValidationError(f"{spec.name}: use complete observation batches")
            self._validate_frame(spec, frame)
            for path, part in self._iter_partitions(spec, frame):
                self._write_observations(spec, path, [part])
            return len(frame)
        if spec.name in research_feeds.QUALITY_FEEDS and "source_quarantined_rows" in frame:
            raise DataValidationError(
                f"{spec.name}: cannot store a read projection as raw evidence"
            )
        if spec.name == "share_float":
            frame = prepare_observations(frame)
        self._validate_frame(spec, frame)

        normalized = self._normalize_types(spec, frame.copy())
        rows_written = 0
        for partition_path, partition_frame in self._iter_partitions(spec, normalized):
            merged = self._merge_existing(spec, partition_path, partition_frame)
            self._atomic_write(partition_path, merged)
            if spec.name == "share_float":
                ambiguous = merged.loc[merged.identity_status.eq("AMBIGUOUS")]
                if not ambiguous.empty:
                    LOGGER.warning(
                        "share_float ambiguous raw observations retained; "
                        "economic identity unresolved",
                        extra={
                            "partition": str(partition_path),
                            "ambiguous_keys": len(ambiguous[list(BUSINESS_KEY)].drop_duplicates()),
                            "ambiguous_observations": len(ambiguous),
                        },
                    )
            rows_written += len(partition_frame)
        return rows_written

    def replace_snapshot(self, spec: DatasetSpec, frame: DataFrame) -> int:
        """Atomically replace a snapshot dataset with a complete non-empty frame."""

        if spec.partitioning != "snapshot":
            raise DataValidationError(f"{spec.name} is not a snapshot dataset")
        if frame.empty:
            raise DataValidationError(f"{spec.name} snapshot refresh returned no rows")
        self._validate_frame(spec, frame)
        path = self.dataset_dir(spec) / "snapshot=latest" / "data.parquet"
        if spec.fetch_mode == "paged_options":
            inventory = paged.verify(spec, frame)
            if any(entry["legacy"] for entry in inventory.values()):
                raise DataValidationError("opt_basic requires verified pages")
            return self._write_observations(spec, path, [frame])
        normalized = self._normalize_types(spec, frame.copy())
        merged = normalized.drop_duplicates(subset=list(spec.primary_key), keep="last")
        sort_columns = [column for column in (*spec.primary_key, spec.date_column or "") if column]
        merged = merged.sort_values(sort_columns).reset_index(drop=True)
        self._atomic_write(path, merged)
        return len(merged)

    def write_event_month(self, spec: DatasetSpec, month: str, frames: list[DataFrame]) -> int:
        """Publish all days, including verified empty responses, in one monthly file."""
        if spec.fetch_mode != "paged_events" or not frames:
            raise DataValidationError("invalid sparse publication")
        for frame in frames:
            if not frame.attrs.get(paged.CONTRACT) or any(
                r["legacy"] or r["day"][:6] != month for r in frame.attrs[paged.CONTRACT].values()
            ):
                raise DataValidationError(f"{spec.name}: invalid observation month")
        path = self.dataset_dir(spec) / f"year={month[:4]}" / f"month={month[4:]}" / "data.parquet"
        return self._write_observations(spec, path, frames)

    def _write_observations(self, spec: DatasetSpec, path: Path, frames: list[DataFrame]) -> int:
        previous = paged.read_partition(spec, path) if path.exists() else None
        archive = False
        if previous is not None:
            if spec.fetch_mode == "paged_options":
                if not previous.ts_code.isin(frames[0].ts_code).all():
                    raise DataValidationError("opt_basic refresh omits prior contracts")
                if "exchange" in previous:
                    exchanges = frames[0].set_index("ts_code").exchange
                    known = previous.dropna(subset=["exchange"])
                    if not known.exchange.eq(known.ts_code.map(exchanges)).all():
                        raise DataValidationError("opt_basic contract exchange changed")
                archive = True
            else:
                archive = not previous.empty and bool(previous.legacy_provenance.all())
            if all(
                set(f.attrs.get(paged.CONTRACT, {})) <= previous.attrs[paged.CONTRACT].keys()
                and paged.CONTRACT in f.attrs
                for f in frames
            ):
                for f in frames:
                    paged.verify(spec, f)
                return 0
        if spec.fetch_mode == "paged_options":
            merged = frames[0]
            written = len(merged)
        else:
            merged = paged.merge(spec, ([previous] if previous is not None else []) + frames)
            written = len(merged) - (len(previous) if previous is not None else 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "observations.tmp"
            merged.to_parquet(stage, index=False)
            verified = paged.read_partition(spec, stage, partition=path)
            if verified.attrs[paged.CONTRACT] != merged.attrs[paged.CONTRACT]:
                raise DataValidationError(f"{spec.name}: page metadata did not survive storage")
            if archive:
                # Retain the exact old inode before the atomic replacement, outside live scans.
                with path.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                history = self.root / ".observation-history" / spec.name / f"{digest}.parquet"
                history.parent.mkdir(parents=True, exist_ok=True)
                if not history.exists():
                    os.link(path, history)
                with history.open("rb") as old:
                    if hashlib.file_digest(old, "sha256").hexdigest() != digest:
                        raise DataValidationError(f"{spec.name}: invalid archived bytes")
            stage.replace(path)
        return written

    def read_dataset(
        self,
        spec: DatasetSpec,
        start_date: str | None = None,
        end_date: str | None = None,
        *,
        include_quarantined: bool = False,
    ) -> DataFrame:
        """Read usable rows by default, or the full raw versions for quality audits."""

        files = self._dataset_files_for_range(spec, start_date, end_date)
        if not files:
            return pd.DataFrame(columns=list(spec.required_columns))
        if spec.fetch_mode in {"paged_events", "paged_options"}:
            frames = [paged.read_partition(spec, file) for file in files]
        else:
            frames = [pd.read_parquet(file) for file in files]
        if spec.name == "share_float":
            frames = [prepare_observations(frame) for frame in frames]
        frame = pd.concat(frames, ignore_index=True)
        if spec.date_column is not None and spec.date_column in frame.columns:
            frame[spec.date_column] = frame[spec.date_column].astype(str)
            # A provider YYYYMM is a period, not a date on the first day of the month.
            if spec.date_column == "month":
                start_date = start_date[:6] if start_date else None
                end_date = end_date[:6] if end_date else None
            if start_date is not None:
                frame = frame[frame[spec.date_column] >= start_date]
            if end_date is not None:
                frame = frame[frame[spec.date_column] <= end_date]
        if spec.name in research_feeds.QUALITY_FEEDS and not frame.empty:
            calendar = self.observation_calendar(spec, start_date, end_date)
            quality = research_feeds.observation_quality(spec.name, frame, calendar)
            frame = frame.assign(source_quality=quality)
            frame["source_quarantined_rows"] = (
                quality.ne("OK").groupby([frame.source_date, frame.source_version]).transform("sum")
            )
            if not include_quarantined:
                frame = frame.loc[quality.eq("OK")]
        return frame.reset_index(drop=True)

    def observation_calendar(
        self, spec: DatasetSpec, start: str | None = None, end: str | None = None
    ) -> dict[str, bool]:
        """Use only this root's configured exchange. Missing is not the same as closed."""
        if spec.name != "bak_basic":
            return {}
        cal = self.read_dataset(DATASET_SPECS["trade_cal"], start, end)
        cal = cal.loc[cal.exchange.eq(self.calendar_exchange)]
        flags = pd.to_numeric(cal.is_open, errors="coerce")
        if cal.cal_date.duplicated().any() or not flags.isin([0, 1]).all():
            raise DataValidationError(f"bak_basic: invalid trade_cal for {self.calendar_exchange}")
        return dict(zip(cal.cal_date, flags.eq(1), strict=True))

    def present_dates(self, spec: DatasetSpec, start_date: str, end_date: str) -> set[str]:
        """Find observed dates without materializing a full history of security rows."""

        column = spec.date_column
        if column is None:
            raise ValueError(f"{spec.name} has no date column")
        if spec.name in research_feeds.QUALITY_FEEDS:
            return self._usable_observation_dates(spec, start_date, end_date)
        files = self._dataset_files_for_range(spec, start_date, end_date)
        scan = ParquetScan(files, spec, [column])
        days: set[str] = set()
        for frame in scan.frames():
            if column in frame:
                days.update(day for day in frame[column].unique() if start_date <= day <= end_date)
        return days

    def _usable_observation_dates(
        self,
        spec: DatasetSpec,
        start: str | None = None,
        end: str | None = None,
        *,
        scope: str | None = None,
    ) -> set[str]:
        files = self._dataset_files_for_range(spec, start, end)
        if not files:
            return set()
        columns = [
            "source_date",
            "source_scope",
            "source_quality",
            *research_feeds.QUALITY_FEEDS[spec.name],
        ]
        scan = ParquetScan(files, spec, columns)
        calendar = self.observation_calendar(spec, start, end)
        dates: set[str] = set()
        for frame in scan.frames():
            if start is not None and end is not None:
                frame = frame.loc[frame.source_date.between(start, end)]
            if scope is not None:
                frame = frame.loc[frame.source_scope.eq(scope)]
            if not frame.empty:
                quality = research_feeds.observation_quality(spec.name, frame, calendar)
                dates.update(frame.loc[quality.eq("OK"), "source_date"].unique())
        return dates

    def observation_dates(self, spec: DatasetSpec, scope: str) -> tuple[str | None, str | None]:
        """A different instrument's maximum must never advance this request."""
        if spec.name in research_feeds.QUALITY_FEEDS:
            usable = self._usable_observation_dates(spec, scope=scope)
            return min(usable, default=None), max(usable, default=None)
        columns = ["source_date", "source_scope"]
        files = sorted(self.dataset_dir(spec).glob("year=*/month=*/data.parquet"))
        dates: set[str] = set()
        for part in ParquetScan(files, spec, columns).frames(columns):
            dates.update(part.loc[part.source_scope.eq(scope), "source_date"].unique())
        return (min(dates), max(dates)) if dates else (None, None)

    def status(self, spec: DatasetSpec) -> DatasetStatus:
        """Report physical raw inventory, not necessarily usable date coverage."""

        files = self._dataset_files_for_range(spec, None, None)
        if not files:
            return DatasetStatus(name=spec.name, exists=False, rows=0, partitions=0)
        columns = None if spec.name == "share_float" else [spec.date_column or ""]
        rows, min_date, max_date = ParquetScan(files, spec, columns).summary()
        snapshot_updated_at: str | None = None
        snapshot_age_days: int | None = None
        if spec.partitioning == "snapshot":
            latest_mtime = max(file.stat().st_mtime for file in files)
            updated_at = datetime.fromtimestamp(latest_mtime, tz=UTC)
            snapshot_updated_at = updated_at.isoformat(timespec="seconds")
            snapshot_age_days = max(0, (datetime.now(UTC) - updated_at).days)
        return DatasetStatus(
            name=spec.name,
            exists=True,
            rows=rows,
            partitions=len(files),
            min_date=min_date,
            max_date=max_date,
            snapshot_updated_at=snapshot_updated_at,
            snapshot_age_days=snapshot_age_days,
        )

    def all_statuses(self) -> list[DatasetStatus]:
        """Return status for all configured datasets."""

        return [self.status(spec) for spec in DATASET_SPECS.values()]

    def max_date(self, spec: DatasetSpec) -> str | None:
        """Return the maximum stored date for an incremental dataset."""

        if spec.name in research_feeds.QUALITY_FEEDS:
            return self.observation_dates(spec, "ALL")[1]
        if spec.name == "share_float":
            files = self._dataset_files_for_range(spec, None, None)
            rows, _, latest = ParquetScan(files, spec, ["ann_date"]).date_summary()
            if rows:
                try:
                    if (
                        latest is None
                        or datetime.strptime(latest, "%Y%m%d").strftime("%Y%m%d") != latest
                    ):
                        raise ValueError(latest)
                except ValueError as error:
                    raise DataValidationError(
                        "share_float has an invalid announcement watermark"
                    ) from error
            return latest
        return self.status(spec).max_date

    def mark_empty_result(
        self,
        spec: DatasetSpec,
        trade_date: str,
        entity: str | None = None,
        reason: str = "empty response allowed by dataset semantics",
    ) -> None:
        """Record that an allowed-empty request completed without rows."""

        path = self.empty_marker_path(spec, trade_date, entity)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{reason}\n", encoding="utf-8")

    def has_empty_result(
        self,
        spec: DatasetSpec,
        trade_date: str,
        entity: str | None = None,
    ) -> bool:
        """Return whether an allowed-empty completion marker exists."""

        return self.empty_marker_path(spec, trade_date, entity).exists()

    def empty_marker_path(
        self,
        spec: DatasetSpec,
        trade_date: str,
        entity: str | None = None,
    ) -> Path:
        """Return path for an allowed-empty completion marker."""

        entity_part = "all" if entity is None else entity.replace("/", "_").replace(".", "_")
        return self.dataset_dir(spec) / "_empty" / f"trade_date={trade_date}" / f"{entity_part}.txt"

    def _validate_frame(self, spec: DatasetSpec, frame: DataFrame) -> None:
        missing = [column for column in spec.required_columns if column not in frame.columns]
        if missing:
            raise DataValidationError(f"{spec.name} is missing required columns: {missing}")
        missing_pk = [column for column in spec.primary_key if column not in frame.columns]
        if missing_pk:
            raise DataValidationError(f"{spec.name} is missing primary-key columns: {missing_pk}")

    def _normalize_types(self, spec: DatasetSpec, frame: DataFrame) -> DataFrame:
        for column in spec.string_columns:
            if column in frame.columns:
                frame[column] = frame[column].astype("string")
        if spec.date_column is not None and spec.date_column in frame.columns:
            frame[spec.date_column] = frame[spec.date_column].astype("string")
        return frame

    def _iter_partitions(self, spec: DatasetSpec, frame: DataFrame) -> list[tuple[Path, DataFrame]]:
        if spec.partitioning == "snapshot":
            return [(self.dataset_dir(spec) / "snapshot=latest" / "data.parquet", frame)]

        if spec.date_column is None:
            raise DataValidationError(
                f"{spec.name} requires a date column for trade_month partitioning"
            )

        partitions: list[tuple[Path, DataFrame]] = []
        dates = frame[spec.date_column].astype(str)
        for year_month, partition_frame in frame.groupby(dates.str.slice(0, 6), sort=True):
            year = str(year_month)[:4]
            month = str(year_month)[4:6]
            path = self.dataset_dir(spec) / f"year={year}" / f"month={month}" / "data.parquet"
            partitions.append((path, partition_frame.copy()))
        return partitions

    def observation_partitions(self, spec: DatasetSpec) -> dict[str, Path]:
        """Only one canonical file may represent each month or option snapshot."""
        root = self.dataset_dir(spec)
        files: dict[str, Path] = {}
        for path in root.rglob("*.parquet"):
            relative = path.relative_to(root)
            if spec.fetch_mode == "paged_events" and len(relative.parts) == 3:
                key = paged.partition_month(spec, relative)
            elif spec.fetch_mode == "paged_options" and relative == Path(
                "snapshot=latest/data.parquet"
            ):
                key = "snapshot"
            else:
                raise DataValidationError(f"{spec.name}: unexpected observation file {relative}")
            files[key] = path
        return files

    def _dataset_files_for_range(
        self,
        spec: DatasetSpec,
        start_date: str | None,
        end_date: str | None,
    ) -> list[Path]:
        if spec.fetch_mode in {"paged_events", "paged_options"}:
            return sorted(
                path
                for key, path in self.observation_partitions(spec).items()
                if key == "snapshot"
                or (
                    (not start_date or key >= start_date[:6])
                    and (not end_date or key <= end_date[:6])
                )
            )
        if spec.partitioning == "snapshot" or spec.date_column is None:
            return sorted(self.dataset_dir(spec).glob("**/*.parquet"))
        if start_date is None and end_date is None:
            return sorted(self.dataset_dir(spec).glob("**/*.parquet"))

        if start_date is None or end_date is None:
            return [
                path
                for path in sorted(self.dataset_dir(spec).glob("year=*/month=*/data.parquet"))
                if (
                    start_date is None
                    or path.parent.parent.name[5:] + path.parent.name[6:] >= start_date[:6]
                )
                and (
                    end_date is None
                    or path.parent.parent.name[5:] + path.parent.name[6:] <= end_date[:6]
                )
            ]
        months = months_in_range(start_date, end_date)
        files: list[Path] = []
        for year_month in months:
            path = (
                self.dataset_dir(spec)
                / f"year={year_month[:4]}"
                / f"month={year_month[4:6]}"
                / "data.parquet"
            )
            if path.exists():
                files.append(path)
        return sorted(files)

    def _merge_existing(self, spec: DatasetSpec, path: Path, frame: DataFrame) -> DataFrame:
        if spec.name == "share_float":
            frames = [pd.read_parquet(path), frame] if path.exists() else [frame]
            return merge_observations(frames)
        if path.exists():
            existing = pd.read_parquet(path)
            if spec.name == "margin_secs" or spec.fetch_mode == "board_day":
                # Missing keys on a replay might be removals OR a partial provider response.
                previous = existing.loc[existing["trade_date"].isin(frame["trade_date"])]
                key = list(spec.primary_key)
                absent = pd.MultiIndex.from_frame(previous[key]).difference(
                    pd.MultiIndex.from_frame(frame[key])
                )
                if len(absent):
                    kind = "membership keys" if spec.name == "margin_secs" else "keys"
                    raise DataValidationError(
                        f"{spec.name} refetch omits {len(absent)} prior {kind} "
                        f"(sample={absent[:3].tolist()}); cannot distinguish a removal "
                        "from incomplete coverage; partition unchanged"
                    )
            merged = pd.concat([existing, frame], ignore_index=True)
        else:
            merged = frame.copy()
        # An identical re-fetch must not move a version's first observation time.
        merged = merged.drop_duplicates(
            subset=list(spec.primary_key),
            keep="first" if spec.fetch_mode == "research_observations" else "last",
        )
        sort_columns = [column for column in (*spec.primary_key, spec.date_column or "") if column]
        return merged.sort_values(sort_columns).reset_index(drop=True)

    @staticmethod
    def _atomic_write(path: Path, frame: DataFrame) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp_dir:
            temp_path = Path(temp_dir) / "data.parquet"
            frame.to_parquet(temp_path, index=False)
            shutil.move(str(temp_path), path)


def months_in_range(start_date: str | None, end_date: str | None) -> list[str]:
    """Return YYYYMM partitions touched by an inclusive date range."""

    if start_date is None and end_date is None:
        return []
    start = pd.Period((start_date or end_date or "")[:6], freq="M")
    end = pd.Period((end_date or start_date or "")[:6], freq="M")
    if start > end:
        return []
    return [period.strftime("%Y%m") for period in pd.period_range(start, end, freq="M")]
