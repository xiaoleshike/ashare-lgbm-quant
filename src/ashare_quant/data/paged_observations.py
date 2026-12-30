"""Lossless sparse disclosures and full option snapshots with page receipts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.data.datasets import DatasetSpec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.research_feeds import checked_days
from ashare_quant.data.tushare_client import TushareClient

CONTRACT = "paged_provider_observations_v1"
INVENTORY_HASH = CONTRACT + "_sha256"
EXCHANGES = ("SSE", "SZSE", "CFFEX", "DCE", "CZCE", "SHFE", "INE", "GFEX")
MAX_OFFSET = 100_000
MAX_PAGES = 128
META = (
    "observation_hash",
    "raw_row_json",
    "source_version",
    "source_ordinal",
    "observed_at_utc",
    "legacy_provenance",
    "identity_status",
)
type Receipt = dict[str, Any]


def _json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _check(spec: DatasetSpec, valid: bool, problem: str) -> None:
    if not valid:
        raise DataValidationError(f"{spec.name}: {problem}")


def _raw(spec: DatasetSpec, frame: pd.DataFrame) -> list[str]:
    _check(
        spec,
        frame.columns.is_unique
        and all(isinstance(k, str) and k.strip() for k in frame)
        and not set(frame).intersection(META)
        and set(spec.required_columns + spec.primary_key).issubset(frame),
        "invalid provider schema",
    )
    try:
        return [
            _json(row) for row in frame.astype(object).where(frame.notna(), None).to_dict("records")
        ]
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{spec.name}: invalid raw values") from exc


def _scope(spec: DatasetSpec, day: str | None) -> list[dict[str, str]]:
    if spec.date_column is None:
        _check(spec, day is None, "unexpected option date")
        return [{"exchange": code} for code in EXCHANGES]
    if not isinstance(day, str):
        raise DataValidationError(f"{spec.name}: missing date")
    checked_days(day, day)
    return [{spec.date_column: day}]


def check_request(spec: DatasetSpec, params: dict[str, str | int]) -> None:
    limit, offset = params.get("limit"), params.get("offset")
    day = params.get(spec.date_column) if spec.date_column else None
    scopes = _scope(spec, day if isinstance(day, str) else None)
    _check(
        spec,
        type(limit) is int
        and 0 < limit <= (spec.response_row_limit or 0)
        and type(offset) is int
        and 0 <= offset <= MAX_OFFSET
        and offset % limit == 0
        and offset // limit < MAX_PAGES
        and {k: v for k, v in params.items() if k not in {"limit", "offset"}} in scopes,
        "invalid page or offset budget exceeded",
    )


def fetch(
    client: TushareClient, spec: DatasetSpec, page_size: int, day: str | None = None
) -> pd.DataFrame:
    """Complete every filter before exposing any row. Full pages need a terminal probe."""
    size = min(page_size, spec.response_row_limit or 0)
    rows: list[str] = []
    pages: list[Receipt] = []
    columns: list[str] | None = None
    for scope in _scope(spec, day):
        seen: set[str] = set()
        for i in range(MAX_PAGES):
            params: dict[str, str | int] = {**scope, "limit": size, "offset": i * size}
            check_request(spec, params)
            frame = client.query(spec.endpoint, **params)
            page = _raw(spec, frame)
            if columns is None:
                columns = sorted(frame.columns)
            _check(spec, columns == sorted(frame.columns), "page schema changed")
            more = frame.attrs.get("has_more")
            _check(spec, more is None or type(more) is bool, "invalid has_more")
            _check(
                spec,
                len(page) <= size and not (len(page) < size and more),
                "invalid page size or truncated page",
            )
            _check(spec, not seen.intersection(page), "overlapping pages")
            if page:
                _check(
                    spec,
                    all(
                        k in frame and frame[k].eq(v).fillna(False).all() for k, v in scope.items()
                    ),
                    "out-of-scope response",
                )
            if not page and i:
                _check(spec, not pages[-1]["has_more"], "missing promised page")
            seen.update(page)
            pages.append(dict(params=params, rows=len(page), has_more=more, sha256=_digest(page)))
            rows.extend(page)
            if len(page) < size:
                break
        else:
            raise DataValidationError(f"{spec.name}: page budget exhausted")
        _check(spec, bool(seen) or spec.date_column is not None, "empty option exchange")
    return _capture(spec, rows, columns or [], day, pages, legacy=False)


def _version(
    spec: DatasetSpec, day: str | None, legacy: bool, columns: list[str], rows: list[str]
) -> str:
    # Order and page size do not identify a new economic observation. Multiplicity does.
    return _digest([CONTRACT, spec.name, day, legacy, columns, sorted(rows)])


def _identity_flags(spec: DatasetSpec, frame: pd.DataFrame) -> pd.Series:
    keys = frame[list(spec.primary_key)]
    ambiguous = keys.duplicated(keep=False) | keys.isna().any(axis=1)
    return ambiguous.map({True: "AMBIGUOUS", False: "SINGLE_OBSERVATION"})


def _bind(spec: DatasetSpec, frame: pd.DataFrame, inventory: dict[str, Receipt]) -> None:
    frame["identity_status"] = _identity_flags(spec, frame)
    # Empty queries have no rows to carry their version; bind the entire footer too.
    frame.attrs[CONTRACT] = inventory
    frame.attrs[INVENTORY_HASH] = _digest(inventory)


def _capture(
    spec: DatasetSpec,
    rows: list[str],
    columns: list[str],
    day: str | None,
    pages: list[Receipt],
    *,
    legacy: bool,
) -> pd.DataFrame:
    version = _version(spec, day, legacy, columns, rows)
    timestamp = None if legacy else datetime.now(UTC).isoformat()
    receipt = dict(
        day=day,
        legacy=legacy,
        columns=columns,
        pages=pages,
        rows=len(rows),
        observed_at_utc=timestamp,
    )
    frame = pd.DataFrame([json.loads(r) for r in rows], columns=columns, dtype=object)
    for column in columns:
        if pd.api.types.infer_dtype(frame[column], skipna=True) == "integer":
            frame[column] = frame[column].astype("Int64")
    frame["raw_row_json"] = rows
    frame["observation_hash"] = [_digest([spec.name, r]) for r in rows]
    frame["source_version"] = version
    frame["source_ordinal"] = range(len(rows))
    frame["observed_at_utc"] = timestamp
    frame["legacy_provenance"] = legacy
    _bind(spec, frame, {version: receipt})
    return frame


def _verify_pages(
    spec: DatasetSpec, receipt: Receipt, rows: list[str], frame: pd.DataFrame
) -> None:
    _check(spec, isinstance(receipt["pages"], list), "invalid page list")
    pages = iter(receipt["pages"])
    position = 0
    for scope in _scope(spec, receipt["day"]):
        seen: set[str] = set()
        size = None
        promised = False
        for i in range(MAX_PAGES):
            page = next(pages)
            params = page["params"]
            check_request(spec, params)
            if size is None:
                size = int(params["limit"])
            count = page["rows"]
            more = page["has_more"]
            _check(
                spec,
                params == {**scope, "limit": size, "offset": i * size}
                and type(count) is int
                and 0 <= count <= size
                and (more is None or type(more) is bool)
                and not (count < size and more)
                and not (promised and not count),
                "invalid page chain",
            )
            current = rows[position : position + count]
            part = frame.iloc[position : position + count]
            _check(
                spec,
                len(current) == count
                and page["sha256"] == _digest(current)
                and not seen.intersection(current)
                and all(k in part and part[k].eq(v).fillna(False).all() for k, v in scope.items()),
                "page hash, overlap or scope mismatch",
            )
            seen.update(current)
            position += count
            promised = bool(more)
            if count < size:
                break
        else:
            raise DataValidationError(f"{spec.name}: no terminal page")
        _check(spec, bool(seen) or spec.date_column is not None, "empty option exchange")
    _check(spec, not list(pages) and position == len(rows), "unexpected page or row")


def verify(spec: DatasetSpec, frame: pd.DataFrame) -> dict[str, Receipt]:
    """Rebuild scope, raw payloads, receipt continuity and identities from stored values."""
    try:
        inventory: dict[str, Receipt] = frame.attrs[CONTRACT]
        _check(
            spec,
            isinstance(inventory, dict)
            and bool(inventory)
            and frame.attrs.get(INVENTORY_HASH) == _digest(inventory)
            and set(META).issubset(frame)
            and pd.api.types.is_integer_dtype(frame.source_ordinal)
            and pd.api.types.is_bool_dtype(frame.legacy_provenance)
            and frame.columns.is_unique,
            "missing or corrupt page inventory",
        )
        _check(
            spec,
            all(isinstance(code, str) and code and code.strip() == code for code in frame.ts_code),
            "missing security identity",
        )
        if spec.date_column is None:
            _check(
                spec,
                len(inventory) == 1
                and not frame.empty
                and not frame.ts_code.duplicated().any()
                and all(isinstance(n, str) and n.strip() for n in frame["name"]),
                "invalid or duplicate option identity",
            )
        else:
            for date in frame[spec.date_column].unique():
                checked_days(date, date)
        expected = _identity_flags(spec, frame)
        _check(spec, frame.identity_status.tolist() == expected.tolist(), "wrong identity flags")
        groups = frame.groupby("source_version", sort=False).indices
        _check(
            spec,
            bool(frame.source_version.notna().all()) and set(groups) <= set(inventory),
            "unbound version",
        )
        provider_columns: set[str] = set()
        for version, receipt in inventory.items():
            part = frame.iloc[groups.get(version, [])]
            columns: list[str] = receipt["columns"]
            legacy = receipt["legacy"]
            stamp = receipt["observed_at_utc"]
            _check(
                spec,
                isinstance(columns, list)
                and all(isinstance(k, str) and k.strip() for k in columns)
                and columns == sorted(set(columns))
                and type(legacy) is bool
                and set(spec.required_columns + spec.primary_key) <= set(columns)
                and not set(columns).intersection(META)
                and type(receipt["rows"]) is int
                and receipt["rows"] == len(part)
                and part.source_ordinal.tolist() == list(range(len(part)))
                and part.legacy_provenance.tolist() == [legacy] * len(part),
                "invalid observation metadata",
            )
            provider_columns.update(columns)
            if legacy:
                _check(
                    spec,
                    stamp is None
                    and receipt["day"] is None
                    and receipt["pages"] == []
                    and bool(part.observed_at_utc.isna().all()),
                    "invalid legacy metadata",
                )
            else:
                _check(
                    spec,
                    datetime.fromisoformat(stamp).tzinfo is not None
                    and part.observed_at_utc.tolist() == [stamp] * len(part),
                    "invalid observation time",
                )
            rows = part.raw_row_json.tolist()
            _check(
                spec,
                _version(spec, receipt["day"], legacy, columns, rows) == version,
                "version mismatch",
            )
            _check(
                spec,
                not part[part.columns.difference([*columns, *META])].notna().any().any(),
                "unbound provider column",
            )
            native = part[columns].astype(object)
            records = native.where(native.notna(), None).to_dict("records")
            for raw, digest, record in zip(rows, part.observation_hash, records, strict=True):
                payload = json.loads(raw)
                _check(
                    spec,
                    _json(payload) == raw
                    and payload == record
                    and digest == _digest([spec.name, raw]),
                    "raw value or row hash mismatch",
                )
            if not legacy:
                _verify_pages(spec, receipt, rows, part)
        _check(spec, set(frame) == provider_columns.union(META), "unexpected provider columns")
        return inventory
    except (
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        OverflowError,
        StopIteration,
        IndexError,
    ) as error:
        raise DataValidationError(
            f"{spec.name}: malformed observations or page receipts"
        ) from error


def prepare(spec: DatasetSpec, frame: pd.DataFrame) -> pd.DataFrame:
    """Old rows remain readable but cannot establish a complete query."""
    if not {CONTRACT, INVENTORY_HASH}.intersection(frame.attrs) and not set(frame).intersection(
        META
    ):
        frame = _capture(spec, _raw(spec, frame), sorted(frame.columns), None, [], legacy=True)
    verify(spec, frame)
    return frame


def merge(spec: DatasetSpec, frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Union complete versions; an identical replay retains its first receipt."""
    inventory: dict[str, Receipt] = {}
    parts = []
    for frame in frames:
        data = prepare(spec, frame)
        new = set(data.attrs[CONTRACT]) - inventory.keys()
        if new:
            parts.append(data.loc[data.source_version.isin(new)])
            inventory.update({k: r for k, r in data.attrs[CONTRACT].items() if k in new})
    result = pd.concat(parts, ignore_index=True)
    _bind(spec, result, inventory)
    return result


def partition_month(spec: DatasetSpec, target: Path) -> str:
    try:
        month = datetime.strptime(
            "/".join(target.parts[-3:]), "year=%Y/month=%m/data.parquet"
        ).strftime("%Y%m")
    except ValueError as exc:
        raise DataValidationError(f"{spec.name}: invalid observation path") from exc
    _check(
        spec,
        target.parts[-3:] == (f"year={month[:4]}", f"month={month[4:]}", "data.parquet"),
        "invalid observation path",
    )
    return month


def read_partition(spec: DatasetSpec, path: Path, *, partition: Path | None = None) -> pd.DataFrame:
    """Check the physical scope as well as the data and embedded page inventory."""
    try:
        frame = prepare(spec, pd.read_parquet(path))
        target = partition or path
        if spec.date_column:
            month = partition_month(spec, target)
            _check(
                spec,
                bool(frame[spec.date_column].astype(str).str.startswith(month).all())
                and all(
                    r["legacy"] or r["day"].startswith(month)
                    for r in frame.attrs[CONTRACT].values()
                ),
                "observation outside partition",
            )
        else:
            _check(
                spec,
                target.parts[-2:] == ("snapshot=latest", "data.parquet"),
                "invalid option snapshot path",
            )
        return frame
    except (ValueError, TypeError, OSError) as error:
        raise DataValidationError(f"{spec.name}: unreadable observation partition") from error


def verified_days(spec: DatasetSpec, frame: pd.DataFrame) -> set[str]:
    return {
        r["day"] for r in frame.attrs[CONTRACT].values() if not r["legacy"] and spec.date_column
    }
