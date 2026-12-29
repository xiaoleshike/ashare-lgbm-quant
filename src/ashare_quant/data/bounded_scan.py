"""Bounded raw-data scans and private, disk-backed validation workspace."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ashare_quant.data.datasets import DatasetSpec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.share_float_observations import (
    BUSINESS_KEY,
    METADATA,
    capture_observations,
    prepare_observations,
    validate_observation_rows,
)

BATCH_ROWS = 65_536


class ParquetScan:
    """Project batches without Hive inference or trusting directory date labels."""

    def __init__(
        self, files: Sequence[Path], spec: DatasetSpec, columns: Sequence[str] | None = None
    ) -> None:
        self.files = files
        self.spec = spec
        # Keep the full schema for validation, but only projected columns have
        # file-wide null promotion resolved by file_prototype.
        self._projection = None if columns is None else tuple(dict.fromkeys(columns))
        prototypes = []
        for path in files:
            with pq.ParquetFile(path) as parquet:  # type: ignore[no-untyped-call]
                prototypes.append(file_prototype(parquet, columns))
        self.file_prototypes = prototypes
        self.prototype = pd.concat(prototypes, ignore_index=True) if prototypes else pd.DataFrame()
        if spec.name == "share_float":
            for column in METADATA:
                if column not in self.prototype:
                    self.prototype[column] = pd.Series(dtype="object")

    @property
    def columns(self) -> list[str]:
        return list(self.prototype.columns)

    def frames(self, columns: Sequence[str] | None = None) -> Iterator[pd.DataFrame]:
        """Read the configured projection, optionally narrowed to fewer columns."""

        if columns is None:
            columns = self._projection
        selected = self.columns if columns is None else [c for c in columns if c in self.columns]
        if self._projection is not None and not set(selected).issubset(self._projection):
            raise DataValidationError(
                f"{self.spec.name}: requested columns outside scan projection"
            )
        date = self.spec.date_column
        sample = self._datetime_sample(date) if date in selected else None
        for path, prototype in zip(self.files, self.file_prototypes, strict=True):
            with pq.ParquetFile(path) as parquet:  # type: ignore[no-untyped-call]
                available = [c for c in selected if c in parquet.schema_arrow.names]
                for batch in parquet.iter_batches(
                    batch_size=BATCH_ROWS, columns=available, use_threads=False
                ):
                    frame = batch.to_pandas().reindex(columns=selected)
                    for column in selected:
                        dtype = self.prototype[column].dtype
                        if column in prototype:
                            frame[column] = frame[column].astype(prototype[column].dtype)
                        frame[column] = frame[column].astype(dtype)
                    if date in frame:
                        values = frame[date]
                        if sample is not None:
                            values = pd.concat([values, sample], ignore_index=True)
                        frame[date] = values.astype(str).iloc[: len(frame)].array
                    yield frame

    def _datetime_sample(self, column: str | None) -> pd.Series | None:
        """Keep pandas' whole-column timestamp display precision across batch boundaries."""

        if column is None or not pd.api.types.is_datetime64_any_dtype(self.prototype[column]):
            return None
        sample: pd.Series | None = None
        best = -2
        for path in self.files:
            with pq.ParquetFile(path) as parquet:  # type: ignore[no-untyped-call]
                if column not in parquet.schema_arrow.names:
                    continue
                for batch in parquet.iter_batches(
                    batch_size=BATCH_ROWS, columns=[column], use_threads=False
                ):
                    values = batch.to_pandas()[column].astype(self.prototype[column].dtype).dropna()
                    if values.empty:
                        continue
                    rank = pd.Series(-1, index=values.index)
                    rank = rank.mask(values.ne(values.dt.normalize()), 0)
                    rank = rank.mask(values.dt.microsecond.ne(0), 3)
                    rank = rank.mask(values.dt.microsecond.mod(1000).ne(0), 6)
                    rank = rank.mask(values.dt.nanosecond.ne(0), 9)
                    highest = int(rank.max())
                    if highest > best:
                        sample = values.loc[rank.eq(highest)].iloc[:1]
                        best = highest
        return sample

    def summary(self) -> tuple[int, str | None, str | None]:
        """Return the logical row count and date range."""

        if self.spec.name != "share_float":
            return self.date_summary()
        rows = 0
        low: str | None = None
        high: str | None = None
        with validation_database() as connection:
            for _ in observation_buckets(connection, self):
                row = connection.execute(
                    "SELECT count(*), min(ann_date), max(ann_date) FROM observations"
                ).fetchone()
                assert row is not None
                count, first, last = row
                if count:
                    rows += count
                    low = first if low is None else min(low, first)
                    high = last if high is None else max(high, last)
        return rows, low, high

    def date_summary(self) -> tuple[int, str | None, str | None]:
        """Use exact string statistics, otherwise scan only the date projection."""

        rows = 0
        low: str | None = None
        high: str | None = None

        def include(values: pd.Series) -> None:
            nonlocal low, high
            if not values.empty:
                dates = values.astype(str).dropna()
                if dates.empty:
                    return
                first, last = str(dates.min()), str(dates.max())
                low = first if low is None else min(low, first)
                high = last if high is None else max(high, last)

        date = self.spec.date_column
        metadata_bounds: list[tuple[str, str]] = []
        usable = date is not None and date in self.columns
        for path in self.files:
            with pq.ParquetFile(path) as parquet:  # type: ignore[no-untyped-call]
                rows += parquet.metadata.num_rows
                if not parquet.metadata.num_rows:
                    continue
                if date not in parquet.schema_arrow.names:
                    usable = False
                    continue
                index = parquet.schema_arrow.get_field_index(date)
                field = parquet.schema_arrow.field(index)
                if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                    usable = False
                    continue
                for number in range(parquet.metadata.num_row_groups):
                    group = parquet.metadata.row_group(number)
                    if not group.num_rows:
                        continue
                    stats = group.column(index).statistics
                    if (
                        stats is None
                        or not stats.has_min_max
                        or not stats.has_null_count
                        or stats.null_count != 0
                        or not isinstance(stats.min, str)
                        or not isinstance(stats.max, str)
                        or stats.min > stats.max
                    ):
                        usable = False
                    else:
                        metadata_bounds.append((stats.min, stats.max))
        if usable and metadata_bounds:
            return (
                rows,
                min(item[0] for item in metadata_bounds),
                max(item[1] for item in metadata_bounds),
            )
        if rows and date in self.columns:
            for frame in self.frames([date]):
                include(frame[date])
            if low is None:
                low = high = "nan"
        return rows, low, high


def file_prototype(parquet: pq.ParquetFile, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Resolve pandas integer promotion over a file, not independently per batch."""

    prototype: pd.DataFrame = parquet.schema_arrow.empty_table().to_pandas()
    for index, column in enumerate(prototype):
        if isinstance(prototype[column].dtype, pd.CategoricalDtype):
            # Empty Arrow dictionaries carry no category values; never cast real rows to them.
            prototype[column] = prototype[column].astype(object)
        if columns is not None and column not in columns:
            continue
        dtype = prototype[column].dtype
        if not pd.api.types.is_integer_dtype(dtype) or isinstance(
            dtype, pd.api.extensions.ExtensionDtype
        ):
            continue
        unknown = False
        has_null = False
        for number in range(parquet.metadata.num_row_groups):
            stats = parquet.metadata.row_group(number).column(index).statistics
            if stats is None or not stats.has_null_count:
                unknown = True
            elif stats.null_count:
                has_null = True
        if unknown and not has_null:
            has_null = any(
                batch.column(0).null_count
                for batch in parquet.iter_batches(  # type: ignore[no-untyped-call]
                    batch_size=BATCH_ROWS, columns=[column], use_threads=False
                )
            )
        if has_null:
            prototype[column] = pd.Series(dtype="float64")
    return prototype


def observation_buckets(
    connection: duckdb.DuckDBPyConnection, scan: ParquetScan, *, validate_combined: bool = False
) -> Iterator[None]:
    """Stage bounded buckets that keep each business key and observation hash together."""

    names: set[int] = set()
    for file_id, (path, prototype) in enumerate(zip(scan.files, scan.file_prototypes, strict=True)):
        with pq.ParquetFile(path) as parquet:  # type: ignore[no-untyped-call]
            legacy = not set(parquet.schema_arrow.names).intersection(METADATA)
            if not legacy and not set(METADATA).issubset(parquet.schema_arrow.names):
                raise DataValidationError("share_float incomplete observation metadata")
            if not parquet.metadata.num_rows:
                prepare_observations(parquet.schema_arrow.empty_table().to_pandas())
            for batch in parquet.iter_batches(batch_size=BATCH_ROWS, use_threads=False):
                frame = batch.to_pandas().astype(prototype.dtypes.to_dict())
                if legacy:
                    frame = capture_observations(frame)
                else:
                    validate_observation_rows(frame)
                    # The existing group validator uses Series.equals, including integer dtype.
                    if frame.identity_variant_count.dtype != "int64":
                        raise DataValidationError(
                            "share_float identity ambiguity annotation mismatch"
                        )
                if validate_combined:
                    # Validation (unlike status) checks bindings again after file concatenation.
                    combined = frame.reindex(columns=scan.columns)
                    provider_columns = [c for c in scan.columns if c not in METADATA]
                    for column in provider_columns:
                        combined[column] = combined[column].astype(scan.prototype[column].dtype)
                    validate_observation_rows(combined)
                projected = frame[
                    [
                        *BUSINESS_KEY,
                        "observation_hash",
                        "identity_status",
                        "identity_variant_count",
                        "legacy_provenance",
                    ]
                ].copy()
                projected.insert(0, "legacy", legacy)
                projected.insert(0, "file_id", file_id)
                # Use the intrinsic announcement date, never the physical partition.
                # The validated observation hash also binds this date.
                days = projected["ann_date"].str.slice(0, 6)
                mapping = {day: hashlib.sha256(day.encode()).digest()[0] for day in days.unique()}
                for bucket, subset in projected.groupby(days.map(mapping), sort=False):
                    number = int(bucket)
                    append_frame(
                        connection, f"share_bucket_{number}", subset, create=number not in names
                    )
                    names.add(number)
    for number in sorted(names):
        connection.execute(f"ALTER TABLE share_bucket_{number} RENAME TO observation_input")
        _normalize_observation_bucket(connection)
        yield
        connection.execute("DROP TABLE observations")


def _normalize_observation_bucket(connection: duckdb.DuckDBPyConnection) -> None:
    duplicate = connection.execute(
        "SELECT 1 FROM observation_input WHERE NOT legacy "
        "GROUP BY file_id, observation_hash HAVING count(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate:
        raise DataValidationError("share_float duplicate observation hash")
    connection.execute(
        "CREATE TABLE observation_groups AS SELECT file_id, ts_code, ann_date, float_date, "
        "holder_name, share_type, count(DISTINCT observation_hash) AS variants "
        "FROM observation_input GROUP BY file_id, ts_code, ann_date, float_date, "
        "holder_name, share_type"
    )
    mismatch = connection.execute(
        "SELECT 1 FROM observation_input i JOIN observation_groups g "
        "USING (file_id, ts_code, ann_date, float_date, holder_name, share_type) "
        "WHERE NOT legacy AND (identity_variant_count IS DISTINCT FROM variants OR "
        "identity_status IS DISTINCT FROM CASE WHEN variants > 1 THEN 'AMBIGUOUS' "
        "ELSE 'SINGLE_OBSERVATION' END) LIMIT 1"
    ).fetchone()
    if mismatch:
        raise DataValidationError("share_float identity ambiguity annotation mismatch")
    # Legacy adaptation deduplicates within each file, never across files.
    connection.execute(
        "CREATE TABLE observations AS SELECT DISTINCT file_id, ts_code, ann_date, float_date, "
        "holder_name, share_type, observation_hash, legacy_provenance, variants, "
        "CASE WHEN variants > 1 THEN 'AMBIGUOUS' ELSE 'SINGLE_OBSERVATION' END identity_status "
        "FROM observation_input JOIN observation_groups "
        "USING (file_id, ts_code, ann_date, float_date, holder_name, share_type)"
    )
    connection.execute("DROP TABLE observation_input")
    connection.execute("DROP TABLE observation_groups")


@contextmanager
def validation_database() -> Iterator[duckdb.DuckDBPyConnection]:
    """Limit SQL resources and clean up both database and spill files on every exit."""

    with tempfile.TemporaryDirectory(prefix="ashare-validation-") as temporary:
        with duckdb.connect(
            str(Path(temporary) / "validation.duckdb"),
            config={
                "memory_limit": "256MB",
                "threads": "1",
                "temp_directory": str(Path(temporary) / "spill"),
                "max_temp_directory_size": "16GB",
                "preserve_insertion_order": "false",
            },
        ) as connection:
            yield connection


def append_frame(
    connection: duckdb.DuckDBPyConnection, table: str, frame: pd.DataFrame, *, create: bool
) -> None:
    """Bulk transfer only a bounded projection to the private SQL database."""

    connection.register("incoming_batch", frame)
    try:
        # Table names are internal constants, never provider data or user input.
        if create:
            connection.execute(f"CREATE TABLE {table} AS SELECT * FROM incoming_batch")  # noqa: S608
        else:
            connection.execute(f"INSERT INTO {table} SELECT * FROM incoming_batch")  # noqa: S608
    finally:
        connection.unregister("incoming_batch")


def primary_keys(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Exact comparable key values, without conflating strings with numeric keys."""

    result = pd.DataFrame(index=frame.index)
    for index, column in enumerate(columns):
        values = frame[column]
        if pd.api.types.is_numeric_dtype(values.dtype):
            keys = values.mask(values.eq(0), 0).astype("string")
        elif isinstance(values.dtype, pd.StringDtype) or pd.api.types.infer_dtype(
            values, skipna=True
        ) in {"string", "empty"}:
            keys = "str:" + values.astype("string")
        else:
            keys = values.map(_object_key).astype("string")
        if len(columns) == 1 and values.dtype == object:
            keys = keys.mask(values.isna(), values.map(_null_key))
        else:
            keys = keys.mask(values.isna(), pd.NA)
        result[f"k{index}"] = keys
    return result


def _object_key(value: object) -> str | None:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (int, float, bool)):
        if isinstance(value, float) and not float("-inf") < value < float("inf"):
            return f"number:{value}"
        numerator, denominator = value.as_integer_ratio()
        return f"number:{numerator}/{denominator}"
    if isinstance(value, str):
        return f"str:{value}"
    return f"{type(value).__name__}:{value!r}"


def _null_key(value: object) -> str:
    return f"null:{type(value).__name__}"
