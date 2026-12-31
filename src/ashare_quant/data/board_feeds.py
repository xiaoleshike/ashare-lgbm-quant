"""Bounded Tushare board requests. One checked session is the unit of storage."""

from __future__ import annotations

from datetime import date
from typing import Protocol

import pandas as pd

from ashare_quant.data.datasets import DatasetSpec, get_dataset_spec
from ashare_quant.data.exceptions import (
    DataValidationError,
    TushareNoDataError,
    TushareRequestError,
)
from ashare_quant.data.source_policy import require_active_datasets
from ashare_quant.data.tushare_client import TushareClient

MAX_PAGES = 256
MAX_OFFSET = 100_000
BOARD_CODES = {
    "ts": r"[0-9]+\.TS",
    "dc": r"BK[0-9]+\.DC",
    "tdx": r"[0-9]+\.TDX",
    "ths": r"[0-9]+\.TI",
}
# THS all-index bars also return 700-series variants. Keep their suffix
# in the key; this is not evidence of membership in the concept directory.
THS_DAILY_CODES = r"(?:[0-9]+|700[0-9]{3}[BR])\.TI"
DC_RANKINGS = ("人气榜", "飙升榜")
LIMIT_POOLS = {
    "limit_list_d": ("limit", ("U", "D", "Z")),
    # Provider spelling, not the similarly named limit_step endpoint.
    "limit_list_ths": ("limit_type", ("涨停池", "连扳池", "冲刺涨停", "炸板池", "跌停池")),
}


def _validate_page(spec: DatasetSpec, day: str, frame: pd.DataFrame) -> None:
    # Legacy concept_detail files predate trade_date. Live pages must still prove the day.
    missing = {*spec.required_columns, "trade_date"} - set(frame.columns)
    if spec.name == "ts_index" and "count" in frame:
        missing.discard("item_size")
    if missing or not frame.columns.is_unique:
        raise DataValidationError(f"{spec.name} invalid columns; missing={sorted(missing)}")
    if not frame.trade_date.astype("string").eq(day).fillna(False).all():
        raise DataValidationError(f"{spec.name} unexpected date for {day}")
    for col in spec.primary_key:
        if not frame[col].astype("string").str.fullmatch(r"\S+", na=False).all():
            raise DataValidationError(f"{spec.name} invalid key {col} on {day}")
    source, _, kind = spec.name.partition("_")
    if kind in {"daily", "index", "member"}:
        codes = frame.ts_code.astype("string")
        pattern = THS_DAILY_CODES if spec.name == "ths_daily" else BOARD_CODES[source]
        invalid = ~codes.str.fullmatch(pattern, na=False)
        if invalid.any():
            sample = codes[invalid].drop_duplicates().head(3).str.slice(0, 32).tolist()
            raise DataValidationError(
                f"{spec.name} unexpected board code on {day}; rows={invalid.sum()} sample={sample}"
            )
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
        column = "idx_count" if source == "tdx" else "item_size"
        if source == "ts" and column not in frame:
            column = "count"
        counts = pd.to_numeric(frame[column], errors="coerce")
        if counts.isna().any() or not (counts.ge(0) & counts.mod(1).eq(0)).all():
            raise DataValidationError(f"{spec.name} invalid member count on {day}")
        if column == "item_size" and "count" in frame:
            reported = pd.to_numeric(frame["count"], errors="coerce")
            if not counts.eq(reported).fillna(False).all():
                raise DataValidationError(f"ts_index conflicting member counts on {day}")
    if "idx_type" in spec.params:
        for column in ("idx_type", "category"):
            if (
                column in frame
                and not frame[column].eq(str(spec.params["idx_type"])).fillna(False).all()
            ):
                raise DataValidationError(f"{spec.name} unexpected {column} on {day}")


class _PageBudgetError(DataValidationError):
    """All pages were valid and full, but a terminal request is out of bounds."""


class RankingAnomalyError(DataValidationError):
    """A terminal ranking response can be replayed, but never accepted as a day."""

    def __init__(self, reason: str, observed: pd.DataFrame) -> None:
        super().__init__(reason)
        self.observed = observed


class _PageClient(Protocol):
    def query(self, endpoint: str, **params: object) -> pd.DataFrame: ...


def _slice(
    client: _PageClient, spec: DatasetSpec, day: str, page_size: int, **filters: str
) -> pd.DataFrame:
    """The SDK discards has_more. Require a terminal page and disjoint keys."""

    size = min(page_size, spec.response_row_limit or page_size)
    membership = spec.fetch_mode == "ths_members_snapshot" or spec.name.endswith("_member")
    pages: list[pd.DataFrame] = []
    seen: set[tuple[object, ...]] = set()
    for page in range(MAX_PAGES):
        offset = page * size
        if offset > MAX_OFFSET:
            raise _PageBudgetError(f"{spec.name} exceeds offset limit on {day}: {offset}")
        try:
            frame = client.query(
                spec.endpoint,
                trade_date=day,
                limit=size,
                offset=offset,
                **spec.params,
                **filters,
            )
        except TushareNoDataError:
            if pages and membership:
                raise
            break
        if len(frame) > size:
            raise DataValidationError(f"{spec.name} exceeded page size on {day}")
        if len(frame) < size and frame.attrs.get("has_more"):
            raise DataValidationError(f"{spec.name} incomplete short page on {day}")
        # The SDK may also return a columnless frame on HTTP failure. Never
        # interpret that as proof of an empty date, last page or empty pool.
        if not len(frame):
            if not {"ts_code", "trade_date"}.issubset(frame):
                raise DataValidationError(f"{spec.name} unverified empty response on {day}")
            # A provider can report has_more on an exactly full final page. Require
            # the next, empty response to prove the same membership schema.
            if membership and (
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
                ranking = frame.data_type.isin(DC_RANKINGS)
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
            reason = f"{spec.name} duplicate or overlapping keys on {day}"
            if spec.name in {"ths_hot", "dc_hot"} and page == 0 and len(frame) < size:
                raise RankingAnomalyError(reason, frame)
            raise DataValidationError(reason)
        pages.append(frame)
        if len(frame) < size:
            break
    else:
        raise _PageBudgetError(f"{spec.name} exceeded page budget on {day}")
    result = pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()
    # Keep the native count and the established storage column. Compare raw
    # schemas across pages before adding the compatibility column.
    if spec.name == "ts_index" and "count" in result and "item_size" not in result:
        result["item_size"] = result["count"]
    return result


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


def _members_by_board(
    client: TushareClient, spec: DatasetSpec, day: str, page_size: int, codes: list[str]
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for code in sorted(codes):
        try:
            part = _slice(client, spec, day, page_size, ts_code=code)
        except DataValidationError as error:
            raise DataValidationError(
                f"{spec.name} incomplete membership for {code} on {day}: {error}"
            ) from error
        if part.empty:
            if spec.name == "dc_member":
                raise DataValidationError(f"{spec.name} missing membership for {code} on {day}")
            continue
        if parts and set(part.columns) != set(parts[0].columns):
            raise DataValidationError(f"{spec.name} schema changed between boards on {day}: {code}")
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _members(
    client: TushareClient,
    spec: DatasetSpec,
    day: str,
    page_size: int,
    directory: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Filter by the same session's directory, never by today's constituents."""

    source = spec.name.partition("_")[0]
    directory_spec = get_dataset_spec(f"{source}_index")
    if directory is None:
        directory = _slice(client, directory_spec, day, page_size)
    else:
        validate_board_slice(directory_spec, day, directory)
    if directory.empty:
        return directory
    boards = directory.set_index("ts_code")
    # DC has no count and the mixed daily feed can exceed the offset ceiling.
    # With a count, reserve room for the terminal request on exact multiples.
    size = min(page_size, spec.response_row_limit or page_size)
    limit = min(MAX_PAGES, MAX_OFFSET // size + 1) * size
    expected = None
    if source != "dc":
        column = "item_size" if source == "ts" else "idx_count"
        expected = pd.to_numeric(boards[column], errors="coerce")
    if expected is None or expected.sum() >= limit:
        members = _members_by_board(client, spec, day, page_size, boards.index.tolist())
    else:
        try:
            members = _slice(client, spec, day, page_size)
        except _PageBudgetError:
            if source != "tdx":
                raise
            # idx_count excludes other board types from the mixed feed. Discard
            # every partial page and start each dated concept from offset zero.
            members = _members_by_board(client, spec, day, page_size, boards.index.tolist())
    return _checked_members(spec, day, members, directory)


def _checked_members(
    spec: DatasetSpec, day: str, members: pd.DataFrame, directory: pd.DataFrame
) -> pd.DataFrame:
    source = spec.name.partition("_")[0]
    boards = directory.set_index("ts_code")
    if members.empty:
        raise DataValidationError(f"{spec.name} missing membership on {day}")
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


def validate_board_slice(
    spec: DatasetSpec, day: str, frame: pd.DataFrame, directory: pd.DataFrame | None = None
) -> None:
    """Recheck a complete daily slice, including its dated directory if applicable."""
    if frame.empty or spec.fetch_mode != "board_day":
        raise DataValidationError(f"{spec.name}: missing board slice on {day}")
    _validate_page(spec, day, frame)
    if frame.duplicated(list(spec.primary_key)).any():
        raise DataValidationError(f"{spec.name}: duplicate keys on {day}")
    if spec.name.endswith("_member"):
        if directory is None or len(_checked_members(spec, day, frame, directory)) != len(frame):
            raise DataValidationError(f"{spec.name}: inconsistent directory on {day}")
    elif directory is not None:
        codes = set(directory.ts_code)
        if not codes.issubset(frame.ts_code) or (
            spec.name != "tdx_daily" and len(frame) != len(codes)
        ):
            raise DataValidationError(f"{spec.name}: inconsistent quotes on {day}")
    if spec.name == "dc_hot" and set(frame.request_hot_type) != set(DC_RANKINGS):
        raise DataValidationError(f"incomplete dc_hot rankings on {day}")
    if spec.name in LIMIT_POOLS:
        column, pools = LIMIT_POOLS[spec.name]
        if not frame[column].isin(pools).all():
            raise DataValidationError(f"{spec.name}: unexpected limit pool on {day}")


def fetch_board_day(
    client: TushareClient,
    spec: DatasetSpec,
    day: str,
    page_size: int,
    *,
    directory: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fetch all pages and requested categories before exposing the day's rows."""

    require_active_datasets((spec.name,))
    if spec.name.endswith("_member"):
        return _members(client, spec, day, page_size, directory)
    if spec.name in LIMIT_POOLS:
        parts = [
            _slice(client, spec, day, page_size, limit_type=pool)
            for pool in LIMIT_POOLS[spec.name][1]
        ]
    elif spec.name == "dc_hot":
        parts = [_slice(client, spec, day, page_size, hot_type=kind) for kind in DC_RANKINGS]
        if len({p.empty for p in parts}) > 1:
            raise RankingAnomalyError(
                f"incomplete dc_hot rankings on {day}", next(p for p in parts if not p.empty)
            )
    else:
        return _slice(client, spec, day, page_size)
    return pd.concat(parts, ignore_index=True)
