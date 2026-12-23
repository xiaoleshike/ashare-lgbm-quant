"""Bounded Tushare board requests. One checked session is the unit of storage."""

from __future__ import annotations

from datetime import date

import pandas as pd

from ashare_quant.data.datasets import DatasetSpec, get_dataset_spec
from ashare_quant.data.exceptions import (
    DataValidationError,
    TushareNoDataError,
    TushareRequestError,
)
from ashare_quant.data.tushare_client import TushareClient

MAX_PAGES = 256
BOARD_CODES = {
    "ts": r"[0-9]+\.TS",
    "dc": r"BK[0-9]+\.DC",
    "tdx": r"[0-9]+\.TDX",
    "ths": r"[0-9]+\.TI",
}
LIMIT_POOLS = {
    "limit_list_d": ("limit", ("U", "D", "Z")),
    # Provider spelling, not the similarly named limit_step endpoint.
    "limit_list_ths": ("limit_type", ("涨停池", "连扳池", "冲刺涨停", "炸板池", "跌停池")),
}


def _validate_page(spec: DatasetSpec, day: str, frame: pd.DataFrame) -> None:
    # Legacy concept_detail files predate trade_date. Live pages must still prove the day.
    missing = {*spec.required_columns, "trade_date"} - set(frame.columns)
    if missing or not frame.columns.is_unique:
        raise DataValidationError(f"{spec.name} invalid columns; missing={sorted(missing)}")
    if not frame.trade_date.astype("string").eq(day).fillna(False).all():
        raise DataValidationError(f"{spec.name} unexpected date for {day}")
    for col in spec.primary_key:
        if not frame[col].astype("string").str.fullmatch(r"\S+", na=False).all():
            raise DataValidationError(f"{spec.name} invalid key {col} on {day}")
    source, _, kind = spec.name.partition("_")
    if kind in {"daily", "index", "member"}:
        if not frame.ts_code.astype("string").str.fullmatch(BOARD_CODES[source], na=False).all():
            raise DataValidationError(f"{spec.name} unexpected board code on {day}")
    if kind == "daily":
        close = pd.to_numeric(frame["close"], errors="coerce")
        if not close.between(0, float("inf"), inclusive="neither").fillna(False).all():
            raise DataValidationError(f"{spec.name} invalid close on {day}")
    if kind == "hot":
        ranks = pd.to_numeric(frame["rank"], errors="coerce")
        if ranks.isna().any() or not (ranks.gt(0) & ranks.mod(1).eq(0)).all():
            raise DataValidationError(f"{spec.name} invalid rank on {day}")
        code_pattern = BOARD_CODES["ths"] if source == "ths" else r"[0-9]{6}\.(SH|SZ|BJ)"
        if not frame.ts_code.astype("string").str.fullmatch(code_pattern, na=False).all():
            raise DataValidationError(f"{spec.name} unexpected market on {day}")
    if (
        kind == "member"
        and not frame.con_code.astype("string")
        .str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", na=False)
        .all()
    ):
        raise DataValidationError(f"{spec.name} invalid member code on {day}")
    if spec.name in {"ts_index", "tdx_index"}:
        counts = pd.to_numeric(
            frame["item_size" if source == "ts" else "idx_count"], errors="coerce"
        )
        if counts.isna().any() or not (counts.ge(0) & counts.mod(1).eq(0)).all():
            raise DataValidationError(f"{spec.name} invalid member count on {day}")
    if "idx_type" in spec.params:
        for column in ("idx_type", "category"):
            if (
                column in frame
                and not frame[column].eq(str(spec.params["idx_type"])).fillna(False).all()
            ):
                raise DataValidationError(f"{spec.name} unexpected {column} on {day}")


def _slice(
    client: TushareClient, spec: DatasetSpec, day: str, page_size: int, **filters: str
) -> pd.DataFrame:
    """The SDK discards has_more. Require a terminal page and disjoint keys."""

    size = min(page_size, spec.response_row_limit or page_size)
    ths_snapshot = spec.fetch_mode == "ths_members_snapshot"
    pages: list[pd.DataFrame] = []
    seen: set[tuple[object, ...]] = set()
    for page in range(MAX_PAGES):
        try:
            frame = client.query(
                spec.endpoint,
                trade_date=day,
                limit=size,
                offset=page * size,
                **spec.params,
                **filters,
            )
        except TushareNoDataError:
            if pages and ths_snapshot:
                raise
            break
        if len(frame) > size:
            raise DataValidationError(f"{spec.name} exceeded page size on {day}")
        if ths_snapshot and len(frame) < size and frame.attrs.get("has_more"):
            raise DataValidationError(f"{spec.name} incomplete short page on {day}")
        # The SDK may also return a columnless frame on HTTP failure. Never
        # interpret that as proof of an empty date, last page or empty pool.
        if not len(frame):
            if not {"ts_code", "trade_date"}.issubset(frame):
                raise DataValidationError(f"{spec.name} unverified empty response on {day}")
            # THS may report has_more on an exactly full final page. Require
            # the next, empty response to prove the same membership schema.
            if ths_snapshot and (
                "con_code" not in frame
                or not frame.columns.is_unique
                or (pages and set(frame.columns) != set(pages[0].columns))
            ):
                raise DataValidationError(f"{spec.name} invalid empty page on {day}")
            break
        if "hot_type" in filters:
            if "request_hot_type" in frame:
                raise DataValidationError("dc_hot reserved request column in response")
            if "data_type" in frame:
                ranking = frame.data_type.isin(["人气榜", "飙升榜"])
                if (ranking & frame.data_type.ne(filters["hot_type"])).any():
                    raise DataValidationError(f"dc_hot unexpected ranking on {day}")
            frame = frame.assign(request_hot_type=filters["hot_type"])
        if pages and set(frame.columns) != set(pages[0].columns):
            raise DataValidationError(f"{spec.name} schema changed between pages on {day}")
        _validate_page(spec, day, frame)
        if "ts_code" in filters and not frame.ts_code.eq(filters["ts_code"]).fillna(False).all():
            raise DataValidationError(
                f"{spec.endpoint} unexpected board for {filters['ts_code']} on {day}"
            )
        if "limit_type" in filters:
            column = LIMIT_POOLS[spec.name][0]
            if not frame[column].eq(filters["limit_type"]).fillna(False).all():
                raise DataValidationError(f"{spec.name} unexpected limit pool on {day}")
        keys = frame[list(spec.primary_key)].astype("string")
        previous = len(seen)
        seen.update(keys.itertuples(index=False, name=None))
        if len(seen) != previous + len(frame):
            raise DataValidationError(f"{spec.name} duplicate or overlapping keys on {day}")
        pages.append(frame)
        if len(frame) < size:
            break
    else:
        raise DataValidationError(f"{spec.name} exceeded page budget on {day}")
    return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()


def validate_ths_day(day: str) -> None:
    try:
        if len(day) != 8 or not day.isdigit():
            raise ValueError(day)
        date.fromisoformat(day)
    except ValueError as error:
        raise DataValidationError(f"invalid ths_member trade_date: {day}") from error


def check_ths_directory(frame: pd.DataFrame) -> None:
    """Never silently shrink the required board set, even for a stored directory."""
    if (
        frame.empty
        or not frame.columns.is_unique
        or "ts_code" not in frame
        or frame.ts_code.duplicated().any()
        or not frame.ts_code.astype("string").str.fullmatch(BOARD_CODES["ths"], na=False).all()
    ):
        raise DataValidationError("invalid ths_index board identity in directory")


def fetch_ths_members(
    client: TushareClient, spec: DatasetSpec, day: str, page_size: int, ts_code: str
) -> pd.DataFrame:
    """Pin a single cross-section; ts_code alone can span many trading dates."""
    try:
        return _slice(client, spec, day, page_size, ts_code=ts_code, fields=",".join(spec.fields))
    except DataValidationError as error:
        raise DataValidationError(f"ths_member {ts_code} on {day}: {error}") from error
    except TushareNoDataError as error:
        raise TushareNoDataError(f"unverified ths_member page for {ts_code} on {day}") from error
    except TushareRequestError as error:
        raise TushareRequestError(f"ths_member {ts_code} on {day}: {error}") from error


def _members(client: TushareClient, spec: DatasetSpec, day: str, page_size: int) -> pd.DataFrame:
    """Filter by the same session's directory, never by today's constituents."""

    source = spec.name.partition("_")[0]
    directory = _slice(client, get_dataset_spec(f"{source}_index"), day, page_size)
    if directory.empty:
        return directory
    members = _slice(client, spec, day, page_size)
    if members.empty:
        raise DataValidationError(f"{spec.name} missing membership on {day}")
    boards = directory.set_index("ts_code")
    included = members.ts_code.isin(boards.index)
    if source == "ts" and not included.all():
        raise DataValidationError(f"{spec.name} unknown board on {day}")
    members = members.loc[included]
    counts = members.groupby("ts_code").size().reindex(boards.index, fill_value=0)
    if source == "dc":
        # No published count. Require presence, not an inference from up/down numbers.
        mismatch = counts.eq(0)
    else:
        column = "item_size" if source == "ts" else "idx_count"
        expected = pd.to_numeric(boards[column], errors="coerce")
        mismatch = expected.isna() | counts.ne(expected)
    if mismatch.any():
        sample = counts.index[mismatch][:3].tolist()
        raise DataValidationError(f"{spec.name} incomplete membership on {day}; sample={sample}")
    return members.reset_index(drop=True)


def fetch_board_day(
    client: TushareClient, spec: DatasetSpec, day: str, page_size: int
) -> pd.DataFrame:
    """Fetch all pages and requested categories before exposing the day's rows."""

    if spec.name.endswith("_member"):
        return _members(client, spec, day, page_size)
    if spec.name in LIMIT_POOLS:
        parts = [
            _slice(client, spec, day, page_size, limit_type=pool)
            for pool in LIMIT_POOLS[spec.name][1]
        ]
    elif spec.name == "dc_hot":
        parts = [
            _slice(client, spec, day, page_size, hot_type=kind) for kind in ("人气榜", "飙升榜")
        ]
        if len({p.empty for p in parts}) > 1:
            raise DataValidationError(f"incomplete dc_hot rankings on {day}")
    else:
        return _slice(client, spec, day, page_size)
    return pd.concat(parts, ignore_index=True)
