"""Bounded security/session diagnostics. Presence is not an execution policy."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

import duckdb
import pandas as pd

from ashare_quant.data.bounded_scan import ParquetScan, validation_database
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.research_feeds import checked_days
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.data.storage import ParquetDataStore

REFERENCES = dict.fromkeys(
    ("adj_factor", "daily_basic", "stk_limit", "stk_factor", "moneyflow", "cyq_chips", "cyq_perf"),
    "daily",
)
REFERENCES["margin_detail"] = "margin_secs"
REFERENCES["daily"] = "daily_basic"
CRITICAL_BELOW = 0.99


@dataclass(frozen=True)
class Coverage:
    dataset: str
    trade_date: str
    reference: str
    expected: int
    matched: int
    missing: int
    extra: int
    coverage: float | None
    severity: str
    missing_sample: tuple[str, ...]

    def alert(self) -> str:
        return (
            f"SECURITY_COVERAGE {self.severity} dataset={self.dataset} date={self.trade_date} "
            f"reference={self.reference} matched={self.matched}/{self.expected} "
            f"coverage={self.coverage} missing={self.missing} extra={self.extra} "
            f"sample={','.join(self.missing_sample)}"
        )


def _keys(
    db: duckdb.DuckDBPyConnection,
    store: ParquetDataStore,
    name: str,
    sessions: tuple[str, ...],
    resolver: SecurityIdentityResolver,
) -> dict[str, set[str]]:
    files = store._dataset_files_for_range(get_dataset_spec(name), sessions[0], sessions[-1])
    result: dict[str, set[str]] = {day: set() for day in sessions}
    if not files:
        return result
    # Reduce price bins in DuckDB before projecting keys to Python.
    rows = db.execute(
        "SELECT trade_date, ts_code, count(*) FROM read_parquet(?, "
        "hive_partitioning=false, union_by_name=true) "
        "WHERE trade_date BETWEEN ? AND ? GROUP BY trade_date, ts_code",
        [[str(p) for p in files], sessions[0], sessions[-1]],
    )
    while batch := rows.fetchmany(8192):
        for date, raw, count in batch:
            day = str(date)
            if day not in result:
                continue
            if not isinstance(raw, str) or not raw.strip():
                raise DataValidationError(f"{name}: invalid security on {day}")
            code = resolver.canonicalize(raw, as_of_date=day)
            if code in result[day] or (count > 1 and name != "cyq_chips"):
                raise DataValidationError(f"{name}: ambiguous security {code} on {day}")
            result[day].add(code)
    return result


def covered_sessions(store: ParquetDataStore, start: str, end: str) -> tuple[str, ...]:
    days = checked_days(start, end)
    cal = get_dataset_spec("trade_cal")
    files = store._dataset_files_for_range(cal, start, end)
    keys = ["exchange", "cal_date", "is_open"]
    selected = []
    for frame in ParquetScan(files, cal, keys).frames():
        if not set(keys).issubset(frame):
            raise DataValidationError("invalid trade_cal schema")
        selected.append(
            frame.loc[
                frame.exchange.eq(store.calendar_exchange) & frame.cal_date.between(start, end)
            ]
        )
    if not selected:
        raise DataValidationError("missing trade_cal")
    calendar = pd.concat(selected, ignore_index=True)
    flags = pd.to_numeric(calendar.is_open, errors="coerce")
    if sorted(calendar.cal_date) != list(days) or not flags.isin([0, 1]).all():
        raise DataValidationError(f"incomplete or invalid trade_cal for {start}..{end}")
    return tuple(sorted(calendar.loc[flags.eq(1), "cal_date"]))


def last_open_session(store: ParquetDataStore, cutoff: str) -> str:
    """Walk back only through verified closed days, never through a calendar hole."""
    checked_days(cutoff, cutoff)
    end = datetime.strptime(cutoff, "%Y%m%d")
    for offset in range(31):
        day = (end - timedelta(days=offset)).strftime("%Y%m%d")
        if covered_sessions(store, day, day):
            return day
    raise DataValidationError(f"no verified session in 31 days through {cutoff}")


def security_coverage(
    store: ParquetDataStore,
    resolver: SecurityIdentityResolver,
    names: Iterable[str],
    start: str,
    end: str,
) -> list[Coverage]:
    sessions = covered_sessions(store, start, end)
    if not sessions:
        raise DataValidationError("no open trade_cal sessions in coverage window")
    reports = []
    references: dict[str, dict[str, set[str]]] = {}
    with validation_database() as db:
        for name in dict.fromkeys(names):
            ref = REFERENCES[name]
            if ref not in references:
                references[ref] = _keys(db, store, ref, sessions, resolver)
            actual = _keys(db, store, name, sessions, resolver)
            for day in sessions:
                expected = references[ref][day]
                missing = expected - actual[day]
                matched = len(expected) - len(missing)
                rate = matched / len(expected) if expected else None
                severity = (
                    "UNVERIFIED"
                    if rate is None
                    else ("CRITICAL" if rate < CRITICAL_BELOW else "WARNING" if missing else "OK")
                )
                reports.append(
                    Coverage(
                        name,
                        day,
                        ref,
                        len(expected),
                        matched,
                        len(missing),
                        len(actual[day] - expected),
                        rate,
                        severity,
                        tuple(sorted(missing)[:5]),
                    )
                )
    return reports
