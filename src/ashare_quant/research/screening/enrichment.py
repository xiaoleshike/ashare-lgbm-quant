"""Signal-date observations and the SSE sessions needed for an H5 report."""

from __future__ import annotations

import math
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

import duckdb

from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore

REFERENCE_INDEX = "000300.SH"


def _date(value: str) -> date:
    try:
        if len(value) == 8 and value.isdecimal():
            return date.fromisoformat(value)
    except ValueError:
        pass
    raise DataValidationError("screening requires a valid YYYYMMDD date")


def resolve_sessions(raw_root: Path, as_of: str) -> tuple[str, str]:
    """Require one unambiguous SSE row per calendar day from T through T+6."""
    day = _date(as_of)
    store = ParquetDataStore(raw_root)
    opens: list[str] = []
    while True:
        end = day.replace(day=monthrange(day.year, day.month)[1])
        try:
            frame = store.read_dataset(
                get_dataset_spec("trade_cal"), day.strftime("%Y%m%d"), end.strftime("%Y%m%d")
            )
        except (OSError, ValueError) as error:
            raise DataValidationError("unreadable SSE trade_cal") from error
        if not {"exchange", "cal_date", "is_open"} <= set(frame.columns):
            raise DataValidationError("incomplete SSE trade_cal schema")
        calendar = frame.loc[frame["exchange"].eq("SSE")]
        while day <= end:
            current = day.strftime("%Y%m%d")
            rows = calendar.loc[calendar["cal_date"].eq(current)]
            if len(rows) != 1:
                raise DataValidationError(f"missing or duplicate SSE trade_cal row on {current}")
            row = rows.iloc[0]
            flag = str(row["is_open"])
            if flag not in {"0", "1"} or (current == as_of and flag != "1"):
                raise DataValidationError(f"invalid SSE trade_cal session on {current}")
            previous = row.get("pretrade_date")
            if opens and previous is not None and str(previous) != opens[-1]:
                raise DataValidationError(f"conflicting SSE trade_cal predecessor on {current}")
            if flag == "1":
                opens.append(current)
                if len(opens) == 7:
                    return opens[1], opens[-1]
            day += timedelta(days=1)


def _finite(value: object) -> float | None:
    if not isinstance(value, int | float | str) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _projection(
    con: duckdb.DuckDBPyConnection,
    raw_root: Path,
    dataset: str,
    as_of: str,
    codes: tuple[str, ...],
    fields: tuple[str, ...],
) -> dict[str, dict[str, float | None]]:
    """Read only requested securities from the canonical signal month partition."""
    path = raw_root / dataset / f"year={as_of[:4]}" / f"month={as_of[4:6]}" / "data.parquet"
    if not path.is_file():
        return {}
    try:
        columns = con.read_parquet(str(path), hive_partitioning=False).columns
        if not {"ts_code", "trade_date"} <= set(columns):
            raise DataValidationError(f"missing screening keys in {dataset}")
        projection = [field if field in columns else "NULL" for field in fields]
        query = f"""
            SELECT ts_code, {", ".join(projection)}
            FROM read_parquet(?, hive_partitioning=false)
            WHERE CAST(trade_date AS VARCHAR) = ? AND ts_code IN (SELECT unnest(?))
        """  # noqa: S608 -- callers provide fixed field names, data is bound separately
        rows = con.execute(query, [str(path), as_of, list(codes)]).fetchall()
    except duckdb.Error as error:
        raise DataValidationError(f"unreadable screening input {dataset}") from error
    result: dict[str, dict[str, float | None]] = {}
    for code, *values in rows:
        if code in result:
            raise DataValidationError(f"ambiguous screening row in {dataset}")
        result[code] = dict(zip(fields, map(_finite, values), strict=True))
    return result


def _positive(value: float | None) -> float | None:
    return value if value is not None and value > 0 else None


def enrich(
    raw_root: Path, processed_root: Path, as_of: str, codes: tuple[str, ...]
) -> dict[str, dict[str, str | float | None]]:
    """Project T close, positive multiples and CSI 300 daily change as a fraction.

    universe_daily.industry inherits the undated stock_basic snapshot. Neither it
    nor its peer averages can be used at T. No financial statements are joined
    without qualified revision and publication evidence.
    """
    _date(as_of)
    if not codes:
        return {}
    if len(set(codes)) != len(codes):
        raise DataValidationError("duplicate screening codes")
    with duckdb.connect() as con:
        daily = _projection(con, raw_root, "daily", as_of, codes, ("close",))
        basic = _projection(con, raw_root, "daily_basic", as_of, codes, ("pe_ttm", "pb"))
        index = _projection(con, raw_root, "index_daily", as_of, (REFERENCE_INDEX,), ("pct_chg",))
    change = index.get(REFERENCE_INDEX, {}).get("pct_chg")
    return {
        code: {
            "industry": None,
            "industry_return": None,
            "close": _positive(daily.get(code, {}).get("close")),
            "pe_ttm": _positive(basic.get(code, {}).get("pe_ttm")),
            "pb": _positive(basic.get(code, {}).get("pb")),
            "market_return": change / 100 if change is not None else None,
        }
        for code in codes
    }
