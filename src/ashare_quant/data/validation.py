"""Bounded-memory validation checks for canonical raw data."""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

from ashare_quant.data import paged_observations as paged
from ashare_quant.data.board_feeds import validate_ths_day
from ashare_quant.data.bounded_scan import (
    ParquetScan,
    append_frame,
    observation_buckets,
    primary_keys,
    validation_database,
)
from ashare_quant.data.datasets import ALL_DATASETS, DatasetSpec, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.quote_coverage import validate_quote_history
from ashare_quant.data.research_feeds import verify_observations
from ashare_quant.data.security_coverage import REFERENCES, last_open_session, security_coverage
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.data.storage import ParquetDataStore

if TYPE_CHECKING:
    from ashare_quant.data.ingestion import DownloadResult

LOGGER = logging.getLogger(__name__)
ValidationStatus = Literal[
    "valid",
    "valid_with_quarantine",
    "invalid",
    "missing",
    "empty",
    "skipped_optional",
    "refresh_failed",
    "pending_publication",
]


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Validation outcome for one dataset."""

    dataset: str
    ok: bool
    status: ValidationStatus
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class _Quality:
    counts: dict[str, int] = field(default_factory=dict)
    samples: dict[str, list[dict[str, object]]] = field(default_factory=dict)

    def add(self, name: str, frame: pd.DataFrame, mask: pd.Series) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(mask.sum())
        samples = self.samples.setdefault(name, [])
        if len(samples) < 5:
            samples.extend(
                {str(key): value for key, value in row.items()}
                for row in frame.loc[mask].head(5 - len(samples)).to_dict("records")
            )

    def count(self, name: str) -> int:
        return self.counts.get(name, 0)


class DataValidator:
    """Run exact global checks with projected batches and private disk-backed SQL."""

    def __init__(
        self,
        store: ParquetDataStore,
        *,
        mapping_path: Path | None = None,
        cutoff: str | None = None,
    ) -> None:
        self._store = store
        self._mapping_path = mapping_path
        self._cutoff = cutoff

    def _scan(self, spec: DatasetSpec) -> ParquetScan:
        quality_columns = {
            "concept_detail": ("trade_date",),
            "daily": ("open", "high", "low", "close"),
            "stk_limit": ("up_limit", "down_limit"),
            "trade_cal": ("is_open",),
        }
        columns = [*spec.primary_key, spec.date_column or "", *quality_columns.get(spec.name, ())]
        return ParquetScan(
            sorted(self._store.dataset_dir(spec).glob("**/*.parquet")),
            spec,
            None
            if spec.name == "share_float" or spec.fetch_mode == "research_observations"
            else columns,
        )

    def validate_dataset(self, spec: DatasetSpec) -> ValidationResult:
        """Validate one dataset, logging low-overhead start/end resource telemetry."""

        started = perf_counter()
        outcome = "error"
        LOGGER.info("data validation start dataset=%s %s", spec.name, _memory_usage())
        try:
            try:
                result = self._validate_dataset(spec)
            except (DataValidationError, duckdb.Error) as error:
                result = ValidationResult(spec.name, False, "invalid", errors=(str(error),))
            outcome = result.status
            return result
        finally:
            LOGGER.info(
                "data validation end dataset=%s status=%s elapsed_seconds=%.3f %s",
                spec.name,
                outcome,
                perf_counter() - started,
                _memory_usage(),
            )

    def _validate_dataset(self, spec: DatasetSpec) -> ValidationResult:
        if spec.fetch_mode in {"paged_events", "paged_options"}:
            return self._paged(spec)
        scan = self._scan(spec)
        if not scan.files:
            return self._absent(spec, empty=False)
        if spec.fetch_mode == "research_observations":
            audit = verify_observations(
                spec.name, scan.frames(), calendar=self._store.observation_calendar(spec)
            )
            if not audit.rows:
                return self._absent(spec, empty=True)
            if audit.days:
                return ValidationResult(
                    spec.name,
                    True,
                    "valid_with_quarantine",
                    warnings=(f"raw integrity only; {audit.summary()}",),
                )
            return ValidationResult(spec.name, True, "valid")
        with validation_database() as connection:
            if spec.name == "share_float":
                return self._share_float(spec, scan, connection)
            errors: list[str] = []
            warnings: list[str] = []
            missing = [c for c in spec.required_columns if c not in scan.columns]
            if missing:
                errors.append(f"missing required columns: {missing}")
            missing_pk = [c for c in spec.primary_key if c not in scan.columns]
            if missing_pk:
                errors.append(f"missing primary-key columns: {missing_pk}")
            columns = list(spec.primary_key)
            if spec.date_column:
                columns.append(spec.date_column)
            if spec.name == "concept_detail" and "trade_date" in scan.columns:
                columns.append("trade_date")
            if spec.name == "daily":
                columns.extend(["ts_code", "trade_date", "open", "high", "low", "close"])
            if spec.name == "stk_limit":
                columns.extend(["ts_code", "trade_date", "up_limit", "down_limit"])
            columns = list(dict.fromkeys(columns))
            connection.execute("CREATE TABLE days (day VARCHAR)")
            connection.execute("CREATE TABLE zero_limits (ts_code VARCHAR, trade_date VARCHAR)")
            quality = _Quality()
            rows = 0
            key_buckets: set[int] = set()
            member_counts: Counter[str] = Counter()
            member_days: set[str] = set()
            for frame in scan.frames(columns):
                if not len(frame):
                    continue
                if not missing_pk:
                    keys = primary_keys(frame, spec.primary_key)
                    if spec.date_column in spec.primary_key:
                        date_key = keys[f"k{spec.primary_key.index(spec.date_column)}"]
                        # Fixed cardinality; intrinsic month prefixes only affect work placement.
                        prefixes = date_key.str.slice(0, 10).fillna("")
                        mapping = {
                            p: hashlib.sha256(p.encode()).digest()[0] for p in prefixes.unique()
                        }
                        buckets = prefixes.map(mapping)
                    else:
                        buckets = pd.Series(0, index=keys.index)
                    for bucket, subset in keys.groupby(buckets, sort=False):
                        number = int(bucket)
                        append_frame(
                            connection, f"keys_{number}", subset, create=number not in key_buckets
                        )
                        key_buckets.add(number)
                rows += len(frame)
                if spec.name == "concept_detail" and not missing_pk:
                    member_counts.update(frame.ts_code.dropna().astype(str))
                    if "trade_date" in frame:
                        member_days.update(frame.trade_date.astype("string").fillna("").unique())
                if spec.date_column in frame:
                    append_frame(
                        connection,
                        "days",
                        pd.DataFrame(
                            {"day": frame[spec.date_column].astype(str).drop_duplicates()}
                        ),
                        create=False,
                    )
                if spec.name == "daily":
                    self._daily_quality(frame, quality)
                if spec.name == "stk_limit":
                    self._limit_quality(frame, quality, connection)
            if not rows:
                return self._absent(spec, empty=True)
            if not missing_pk:
                names = ", ".join(f"k{i}" for i in range(len(spec.primary_key)))
                duplicates = sum(
                    _count(
                        connection,
                        "SELECT coalesce(sum(n - 1), 0) FROM "  # noqa: S608
                        f"(SELECT count(*) n FROM keys_{bucket} GROUP BY {names})",
                    )
                    for bucket in sorted(key_buckets)
                )
                if duplicates:
                    errors.append(f"primary key is not unique; duplicate rows={duplicates}")
            if spec.uses_trade_calendar and not spec.allow_empty_trading_days:
                if spec.date_column in scan.columns:
                    warnings.extend(self._missing_trading_days(connection))
            if spec.name == "daily":
                warnings.extend(self._daily_messages(quality))
            if spec.name == "concept_detail" and not errors:
                warnings.extend(self._concept_warnings(member_counts))
                if "trade_date" not in scan.columns:
                    warnings.append("legacy ths_member snapshot: trade_date unverified")
                elif len(member_days) != 1:
                    errors.append("ths_member snapshot requires one valid trade_date")
                else:
                    validate_ths_day(next(iter(member_days)))
            if spec.name == "stk_limit":
                limit_errors, limit_warnings = self._limit_messages(quality, connection)
                errors.extend(limit_errors)
                warnings.extend(limit_warnings)
            return ValidationResult(
                spec.name,
                not errors,
                "invalid" if errors else "valid",
                tuple(errors),
                tuple(warnings),
            )

    def _paged(self, spec: DatasetSpec) -> ValidationResult:
        paths = self._store._dataset_files_for_range(spec, None, None)
        if not paths:
            return self._absent(spec, empty=False)
        legacy = ambiguous = empty = rows = 0
        for path in paths:
            frame = paged.read_partition(spec, path)
            rows += len(frame)
            legacy += int(frame.legacy_provenance.sum())
            ambiguous += int(frame.identity_status.eq("AMBIGUOUS").sum())
            empty += sum(not r["rows"] for r in frame.attrs[paged.CONTRACT].values())
        warnings = []
        if legacy or not rows:
            warnings.append(
                f"SOURCE_COMPLETENESS_UNVERIFIED {spec.name} legacy_rows={legacy} "
                f"empty_versions={empty}"
            )
        if ambiguous:
            warnings.append(
                f"{spec.name}: AMBIGUOUS business keys affect {ambiguous} observations; "
                "not distinct events"
            )
        return ValidationResult(spec.name, True, "valid", warnings=tuple(warnings))

    def _concept_warnings(self, counts: Counter[str]) -> list[str]:
        """Latest-only THS snapshots may have different observation times."""

        directory = self._store.read_dataset(get_dataset_spec("concept"))
        if directory.empty or not {"ts_code", "count"}.issubset(directory):
            return ["ths_index counts unavailable; cannot reconcile ths_member snapshot"]
        codes = directory.ts_code.astype(str)
        expected = pd.to_numeric(directory["count"], errors="coerce")
        actual = codes.map(dict(counts))
        missing = sorted(codes[actual.isna() & expected.ne(0).fillna(True)])
        extra = sorted(set(counts).difference(codes))
        changed = int((actual.notna() & expected.notna() & actual.ne(expected)).sum())
        unknown = int(expected.isna().sum())
        if missing or extra or changed or unknown:
            return [
                f"THS snapshot mismatch: missing_boards={len(missing)} sample={missing[:3]} "
                f"extra_boards={len(extra)} count_differences={changed} unknown_counts={unknown}; "
                "directory and members may be from different refreshes"
            ]
        return []

    @staticmethod
    def _absent(spec: DatasetSpec, *, empty: bool) -> ValidationResult:
        description = "empty" if empty else "not downloaded"
        if spec.optional:
            return ValidationResult(
                spec.name,
                True,
                "skipped_optional",
                warnings=(f"optional dataset is {description}; skipped validation",),
            )
        return ValidationResult(
            spec.name,
            False,
            "empty" if empty else "missing",
            errors=(f"required dataset is {description}",),
        )

    @staticmethod
    def _share_float(
        spec: DatasetSpec, scan: ParquetScan, connection: duckdb.DuckDBPyConnection
    ) -> ValidationResult:
        rows = duplicates = groups = ambiguous = 0
        mismatch = legacy = False
        for _ in observation_buckets(connection, scan, validate_combined=True):
            rows += _count(connection, "SELECT count(*) FROM observations")
            duplicates += _count(
                connection,
                "SELECT coalesce(sum(n-1), 0) FROM "
                "(SELECT count(*) n FROM observations GROUP BY observation_hash)",
            )
            mismatch = (
                mismatch
                or connection.execute(
                    "SELECT 1 FROM observations JOIN (SELECT ts_code, ann_date, float_date, "
                    "holder_name, share_type, count(DISTINCT observation_hash) n FROM observations "
                    "GROUP BY ts_code, ann_date, float_date, holder_name, share_type) "
                    "USING (ts_code, ann_date, float_date, holder_name, share_type) "
                    "WHERE variants != n LIMIT 1"
                ).fetchone()
                is not None
            )
            groups += _count(
                connection,
                "SELECT count(*) FROM (SELECT DISTINCT ts_code, ann_date, float_date, "
                "holder_name, share_type FROM observations WHERE variants > 1)",
            )
            ambiguous += _count(connection, "SELECT count(*) FROM observations WHERE variants > 1")
            legacy = legacy or bool(
                _count(connection, "SELECT count(*) FROM observations WHERE legacy_provenance")
            )
        if not rows:
            return DataValidator._absent(spec, empty=True)
        errors: list[str] = []
        warnings: list[str] = []
        missing = [c for c in spec.required_columns if c not in scan.columns]
        if missing:
            errors.append(f"missing required columns: {missing}")
        if duplicates:
            errors.extend(
                [
                    f"primary key is not unique; duplicate rows={duplicates}",
                    "share_float duplicate observation hash",
                ]
            )
        elif mismatch:
            errors.append("share_float identity ambiguity annotation mismatch")
        if not errors:
            if groups:
                warnings.append(
                    f"share_float AMBIGUOUS business identities={groups}; "
                    f"observations={ambiguous}; "
                    "all variants retained, not resolved economic events; "
                    "do not sum or select a winner"
                )
            if legacy:
                warnings.append("share_float includes legacy observations with unknown requests")
        return ValidationResult(
            spec.name, not errors, "invalid" if errors else "valid", tuple(errors), tuple(warnings)
        )

    @staticmethod
    def _daily_quality(frame: pd.DataFrame, quality: _Quality) -> None:
        columns = ["ts_code", "trade_date", "open", "high", "low", "close"]
        if not set(columns).issubset(frame.columns):
            return
        working = frame[columns]
        prices = working[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
        bad = (
            (prices.high < prices[["open", "close"]].max(axis=1))
            | (prices.low > prices[["open", "close"]].min(axis=1))
            | (prices.high < prices.low)
        )
        quality.add("bad", working, bad)
        quality.add("pre", working, bad & (working.trade_date < "20200101"))
        quality.add("post", working, bad & (working.trade_date >= "20200101"))

    @staticmethod
    def _daily_messages(quality: _Quality) -> list[str]:
        warnings = []
        for name, rule in (("pre", "exclude rows"), ("post", "mark rows unavailable")):
            count = quality.count(name)
            if count:
                warnings.append(
                    f"daily has {count} {name}-2020 invalid OHLC rows; "
                    f"cleaning rule: {rule}; samples={quality.samples['bad']}"
                )
        return warnings

    @staticmethod
    def _limit_quality(
        frame: pd.DataFrame, quality: _Quality, connection: duckdb.DuckDBPyConnection
    ) -> None:
        columns = ["ts_code", "trade_date", "up_limit", "down_limit"]
        if not set(columns).issubset(frame.columns):
            return
        working = frame[columns].copy()
        working["ts_code"] = working.ts_code.astype(str)
        working["trade_date"] = working.trade_date.astype(str)
        prices = working[["up_limit", "down_limit"]].apply(pd.to_numeric, errors="coerce")
        up, down = prices.up_limit, prices.down_limit
        sentinel = up.eq(99999.99) & down.eq(0)
        zero = up.eq(0) & down.eq(0)
        for name, mask in (
            ("null", up.isna() | down.isna()),
            ("order", up.lt(down) & ~sentinel),
            ("nonpositive", ((up <= 0) | (down <= 0)) & ~sentinel & ~zero),
            ("sentinel", sentinel),
            ("zero", zero),
        ):
            quality.add(name, working, mask)
        if zero.any():
            append_frame(
                connection,
                "zero_limits",
                working.loc[zero, ["ts_code", "trade_date"]].drop_duplicates(),
                create=False,
            )

    def _limit_messages(
        self, quality: _Quality, connection: duckdb.DuckDBPyConnection
    ) -> tuple[list[str], list[str]]:
        errors: list[str] = []
        warnings: list[str] = []
        for name, message in (
            ("null", "rows with null limit prices"),
            ("order", "rows where up_limit < down_limit"),
            ("nonpositive", "unexpected non-positive limit rows"),
        ):
            count = quality.count(name)
            if count:
                suffix = f"; samples={quality.samples[name]}" if name == "nonpositive" else ""
                errors.append(f"stk_limit has {count} {message}{suffix}")
        if quality.count("sentinel"):
            warnings.append(
                f"stk_limit has {quality.count('sentinel')} no-price-limit sentinel rows "
                "(up_limit=99999.99, down_limit=0); cleaning rule: treat as no limit, "
                f"not as executable prices; samples={quality.samples['sentinel']}"
            )
        count = quality.count("zero")
        if count:
            suspend = self._scan(get_dataset_spec("suspend_d"))
            connection.execute("CREATE TABLE suspension (ts_code VARCHAR, trade_date VARCHAR)")
            available = False
            if {"ts_code", "trade_date"}.issubset(suspend.columns):
                for frame in suspend.frames(["ts_code", "trade_date"]):
                    if not frame.empty:
                        available = True
                        append_frame(
                            connection,
                            "suspension",
                            frame.astype(str).drop_duplicates(),
                            create=False,
                        )
            samples = quality.samples["zero"]
            if not available:
                warnings.append(
                    f"stk_limit has {count} zero-limit rows (up_limit=0, down_limit=0); "
                    "suspend_d is unavailable, so suspension status was not confirmed; "
                    f"samples={samples}"
                )
            else:
                unmatched = _count(
                    connection,
                    "SELECT count(*) FROM (SELECT DISTINCT * FROM zero_limits) z "
                    "WHERE NOT EXISTS (SELECT 1 FROM suspension s WHERE "
                    "s.ts_code = z.ts_code AND s.trade_date = z.trade_date)",
                )
                if unmatched:
                    errors.append(
                        f"stk_limit has {unmatched} zero-limit rows without matching "
                        f"suspend_d records; samples={samples}"
                    )
                else:
                    warnings.append(
                        f"stk_limit has {count} suspended zero-limit rows; cleaning rule: "
                        "treat as no executable limit price and exclude from tradable universe; "
                        f"samples={samples}"
                    )
        return errors, warnings

    def _missing_trading_days(self, connection: duckdb.DuckDBPyConnection) -> list[str]:
        calendar = self._scan(get_dataset_spec("trade_cal"))
        connection.execute("CREATE TABLE calendar (day VARCHAR, is_open BOOLEAN)")
        available = False
        if {"cal_date", "is_open"}.issubset(calendar.columns):
            for frame in calendar.frames(["cal_date", "is_open"]):
                if not frame.empty:
                    available = True
                    append_frame(
                        connection,
                        "calendar",
                        pd.DataFrame(
                            {
                                "day": frame.cal_date.astype(str),
                                "is_open": frame.is_open.astype(int) == 1,
                            }
                        ),
                        create=False,
                    )
        if not available:
            return ["trade_cal is unavailable; cannot check trading-day coverage"]
        connection.execute(
            "CREATE TABLE missing_days AS SELECT DISTINCT day FROM calendar c "
            "WHERE is_open AND day >= (SELECT min(day) FROM days) AND day <= ? "
            "AND NOT EXISTS (SELECT 1 FROM days d WHERE d.day = c.day)",
            [self._cutoff or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")],
        )
        count = _count(connection, "SELECT count(*) FROM missing_days")
        if not count:
            return []
        preview = ", ".join(
            row[0]
            for row in connection.execute(
                "SELECT day FROM missing_days ORDER BY day LIMIT 5"
            ).fetchall()
        )
        return [f"missing {count} open trading days from trade_cal; first={preview}"]

    def validate_all(
        self,
        dataset_names: tuple[str, ...] | None = None,
        *,
        downloads: list[DownloadResult] | None = None,
    ) -> list[ValidationResult]:
        """Validate stored bytes and, when requested, this invocation's refreshes."""

        specs = [get_dataset_spec(name) for name in dataset_names or ALL_DATASETS]
        failed = {item.dataset: item.message for item in downloads or () if item.refresh_failed}
        pending = {item.dataset: item for item in downloads or () if item.pending_dates}
        results = []
        for spec in specs:
            result = self.validate_dataset(spec)
            if spec.name in failed:
                # A valid prior snapshot cannot certify a failed replacement.
                result = ValidationResult(
                    spec.name,
                    False,
                    "refresh_failed",
                    (f"{spec.name}: {failed[spec.name]}", *result.errors),
                    result.warnings,
                )
            results.append(result)
        valid = {r.dataset for r in results if r.ok}
        if {"daily", "adj_factor"} <= valid:
            from ashare_quant.config.settings import SecurityIdentitySettings

            try:
                deferred = pending.get("adj_factor")
                validate_quote_history(
                    self._store,
                    self._mapping_path or SecurityIdentitySettings().mapping_path,
                    unpublished=deferred.pending_dates if deferred else (),
                )
            except (DataValidationError, duckdb.Error, OSError, ValueError) as error:
                results = [
                    ValidationResult(r.dataset, False, "invalid", (str(error),), r.warnings)
                    if r.dataset == "adj_factor"
                    else r
                    for r in results
                ]
        # Standalone validation and production readiness never receive this
        # collection-only deferral. Keep gap and security alerts visible.
        return [
            replace(
                r, status="pending_publication", warnings=(*r.warnings, pending[r.dataset].message)
            )
            if r.dataset in pending and r.status == "valid"
            else r
            for r in self._coverage_alerts(results, pending)
        ]

    def _coverage_alerts(
        self, results: list[ValidationResult], pending: dict[str, DownloadResult]
    ) -> list[ValidationResult]:
        """Use the latest reference session for routine checks; range audits are explicit."""
        from ashare_quant.config.settings import SecurityIdentitySettings

        targets = [r for r in results if r.dataset in REFERENCES and r.status == "valid"]
        if not targets:
            return results
        alerts: dict[str, str] = {}
        groups: dict[tuple[str, str | None], list[str]] = {}
        for target in targets:
            name = target.dataset
            ref = REFERENCES[name]
            bounds = [pending[k].provider_latest for k in (name, ref) if k in pending]
            if None in bounds:
                alerts[name] = f"SECURITY_COVERAGE UNVERIFIED dataset={name}: pending publication"
                continue
            bound = min((d for d in bounds if d), default=None)
            groups.setdefault((ref, bound), []).append(name)
        for (ref, bound), names in groups.items():
            try:
                day = (
                    last_open_session(self._store, self._cutoff)
                    if self._cutoff
                    else self._store.max_date(get_dataset_spec(ref))
                )
                if not day:
                    raise DataValidationError(f"no {ref} reference date")
                if bound and bound < day:
                    day = bound
                resolver = SecurityIdentityResolver.from_path(
                    self._mapping_path or SecurityIdentitySettings().mapping_path
                )
                for row in security_coverage(self._store, resolver, names, day, day):
                    if row.severity != "OK":
                        alerts[row.dataset] = row.alert()
                    elif bound:
                        alerts[row.dataset] = (
                            f"SECURITY_COVERAGE PENDING dataset={row.dataset} "
                            f"reference={ref} checked_through={day}"
                        )
            except (DataValidationError, duckdb.Error, OSError, ValueError) as error:
                for name in names:
                    alerts[name] = f"SECURITY_COVERAGE UNVERIFIED dataset={name}: {error}"
        return [
            replace(r, warnings=(*r.warnings, alerts[r.dataset])) if r.dataset in alerts else r
            for r in results
        ]


def _count(connection: duckdb.DuckDBPyConnection, query: str) -> int:
    row = connection.execute(query).fetchone()
    assert row is not None
    return int(row[0])


def _memory_usage() -> str:
    """Linux telemetry is optional and must never change a validation outcome."""

    try:
        values = {}
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(":")
            if key in {"VmRSS", "VmHWM"}:
                values[key] = value.strip()
        return f"rss={values.get('VmRSS', 'unavailable')} hwm={values.get('VmHWM', 'unavailable')}"
    except (OSError, UnicodeError):
        return "rss=unavailable hwm=unavailable"
