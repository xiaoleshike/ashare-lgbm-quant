"""Temporary input fixtures for the screening capture path."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.research.screening.enrichment import enrich, resolve_sessions


def write_calendar(raw_root: Path, as_of: str = "20240102") -> None:
    """Write a synthetic, complete SSE calendar with weekday sessions for tests."""
    start = date.fromisoformat(as_of)
    days = [start + timedelta(days=i) for i in range(15)]
    frame = pd.DataFrame(
        {
            "exchange": "SSE",
            "cal_date": [day.strftime("%Y%m%d") for day in days],
            "is_open": [int(day.weekday() < 5) for day in days],
        }
    )
    ParquetDataStore(raw_root).write(get_dataset_spec("trade_cal"), frame)


def test_sessions_count_exchange_sessions_across_year_boundary(tmp_path: Path) -> None:
    write_calendar(tmp_path, "20231229")
    path = tmp_path / "trade_cal/year=2024/month=01/data.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame["cal_date"].eq("20240101"), "is_open"] = 0
    frame.to_parquet(path, index=False)
    assert resolve_sessions(tmp_path, "20231229") == ("20240102", "20240109")


@pytest.mark.parametrize("fault", ["missing", "duplicate", "closed", "invalid", "previous"])
def test_sessions_reject_ambiguous_calendar(tmp_path: Path, fault: str) -> None:
    write_calendar(tmp_path)
    path = tmp_path / "trade_cal/year=2024/month=01/data.parquet"
    frame = pd.read_parquet(path)
    if fault == "missing":
        frame.loc[frame["cal_date"].eq("20240106"), "exchange"] = "SZSE"
    elif fault == "duplicate":
        frame = pd.concat([frame, frame.iloc[[1]]])
    elif fault == "closed":
        frame.loc[0, "is_open"] = 0
    elif fault == "invalid":
        frame.loc[2, "is_open"] = 2
    elif fault == "previous":
        frame["pretrade_date"] = "20231220"
    frame.to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="SSE"):
        resolve_sessions(tmp_path, "20240102")


@pytest.mark.parametrize("as_of", ["20240102", "20240231", "2024131"])
def test_sessions_do_not_guess_dates(tmp_path: Path, as_of: str) -> None:
    with pytest.raises(DataValidationError):
        resolve_sessions(tmp_path, as_of)


def _write_day(root: Path, dataset: str, rows: list[dict]) -> None:
    path = root / dataset / "year=2024/month=01/data.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_enrich_uses_only_signal_day_and_qualified_sources(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    key = dict(ts_code="000001.SZ", trade_date="20240102")
    other = dict(ts_code="000002.SZ", trade_date="20240102")
    next_day = dict(ts_code="000001.SZ", trade_date="20240103")
    _write_day(raw, "daily", [{**key, "close": 9.8}, {**other, "close": float("inf")}])
    _write_day(
        raw,
        "daily_basic",
        [
            {**key, "pe_ttm": 12.5, "pb": 1.2},
            {**other, "pe_ttm": -9.5, "pb": 0.0},
        ],
    )
    _write_day(
        raw,
        "index_daily",
        [
            dict(ts_code="000300.SH", trade_date="20240102", pct_chg=-1.5),
            dict(ts_code="000001.SH", trade_date="20240102", pct_chg=3.5),
        ],
    )
    _write_day(processed, "universe_daily", [{**key, "industry": "银行"}])
    _write_day(raw, "fina_indicator", [{**key, "roe": 38}])
    codes = ("000001.SZ", "000002.SZ", "000003.SZ")
    result = enrich(raw, processed, "20240102", codes)
    assert list(result) == list(codes)
    assert result[codes[0]] == {
        "industry": None,
        "industry_return": None,
        "close": 9.8,
        "pe_ttm": 12.5,
        "pb": 1.2,
        "market_return": -0.015,
    }
    assert result[codes[1]] == result[codes[2]]
    assert result[codes[1]]["close"] is None
    _write_day(raw, "daily", [{**key, "close": 9.8}, {**next_day, "close": 999.0}])
    assert enrich(raw, processed, "20240102", codes) == result


def test_enrich_keeps_independent_missing_fields_and_empty_input(tmp_path: Path) -> None:
    assert enrich(tmp_path, tmp_path, "20240102", ()) == {}
    key = dict(ts_code="000001.SZ", trade_date="20240102")
    _write_day(tmp_path, "daily_basic", [{**key, "pb": 2.5}])
    result = enrich(tmp_path, tmp_path, "20240102", ("000001.SZ",))["000001.SZ"]
    assert result.pop("pb") == 2.5
    assert set(result.values()) == {None}


def test_enrich_rejects_ambiguous_rows(tmp_path: Path) -> None:
    row = dict(ts_code="000001.SZ", trade_date="20240102", close=7.1)
    _write_day(tmp_path, "daily", [row, row])
    with pytest.raises(DataValidationError, match="ambiguous"):
        enrich(tmp_path, tmp_path, "20240102", ("000001.SZ",))
