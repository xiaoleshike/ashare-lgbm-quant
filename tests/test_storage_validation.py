from __future__ import annotations

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.validation import DataValidator


def _forbid_history(*args, **kwargs):
    raise AssertionError("whole-history pandas read is forbidden")


def test_cli_joint_validation_checks_older_days_and_verified_aliases(tmp_path, monkeypatch, capsys):
    from ashare_quant import cli

    store = ParquetDataStore(tmp_path)
    quote = dict(ts_code="430017.BJ", open=10, high=10, low=10, close=10, vol=100)
    days = ["20240131", "20240201"]
    store.write(get_dataset_spec("daily"), pd.DataFrame([{**quote, "trade_date": d} for d in days]))
    spec = get_dataset_spec("adj_factor")
    store.write(
        spec,
        pd.DataFrame(
            {"ts_code": ["000001.SZ", "920017.BJ"], "trade_date": days, "adj_factor": [1.0, 1.0]}
        ),
    )
    monkeypatch.setattr(ParquetDataStore, "read_dataset", _forbid_history)
    cmd = ["data", "--storage-root", str(tmp_path), "validate", "--dataset", "daily"]
    assert cli.main(cmd) == 0
    cmd += ["--dataset", "adj_factor"]
    assert cli.main(cmd) == 1
    text = capsys.readouterr().out
    assert "20240131" in text and "920017.BJ" in text
    store.write(spec, pd.DataFrame([dict(ts_code="920017.BJ", trade_date=days[0], adj_factor=1.0)]))
    assert cli.main(cmd) == 0
    store.write(spec, pd.DataFrame([dict(ts_code="430017.BJ", trade_date=days[0], adj_factor=2.0)]))
    assert cli.main(cmd) == 1


def test_status_and_validator_do_not_read_whole_history(tmp_path, monkeypatch) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("cyq_chips")
    for number in range(2):
        path = store.dataset_dir(spec) / f"part{number}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "trade_date": ["20240102"],
                "price": [1.0],
                "percent": [20.0],
            }
        ).to_parquet(path, index=False)
    monkeypatch.setattr(store, "read_dataset", _forbid_history)
    assert store.status(spec).rows == 2
    assert store.max_date(spec) == "20240102"
    result = DataValidator(store).validate_dataset(spec)
    assert result.errors == ("primary key is not unique; duplicate rows=1",)


@pytest.mark.parametrize("statistics", [True, False])
def test_status_matches_pandas_dates_with_nulls_and_schema_drift(
    tmp_path, monkeypatch, statistics
) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("daily")
    frames = [
        pd.DataFrame({"trade_date": pd.Series(["20240103", None], dtype="string")}),
        pd.DataFrame({"trade_date": ["20230101", None]}),
        pd.DataFrame({"unrelated": [1]}),
        pd.DataFrame({"trade_date": pd.Series([], dtype="string")}),
    ]
    for number, frame in enumerate(frames):
        path = store.dataset_dir(spec) / f"part{number}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False, write_statistics=statistics)
    expected = store.read_dataset(spec)
    monkeypatch.setattr(store, "read_dataset", _forbid_history)
    result = store.status(spec)
    assert result.rows == len(expected)
    assert (result.min_date, result.max_date) == (
        expected.trade_date.astype(str).min(),
        expected.trade_date.astype(str).max(),
    )


def test_cli_validate_uses_bounded_consumer(tmp_path, monkeypatch, capsys) -> None:
    from ashare_quant import cli

    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("stock_basic")
    store.write(
        spec,
        pd.DataFrame({"ts_code": ["a"], "symbol": ["a"], "name": ["A"], "list_date": ["20240101"]}),
    )
    monkeypatch.setattr(ParquetDataStore, "read_dataset", _forbid_history)
    assert (
        cli.main(["data", "--storage-root", str(tmp_path), "validate", "--dataset", "stock_basic"])
        == 0
    )
    assert "status=valid" in capsys.readouterr().out


def test_update_max_date_uses_bounded_consumer(tmp_path, monkeypatch) -> None:
    from ashare_quant.config import load_settings
    from ashare_quant.data.ingestion import DataIngestionService

    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("share_float")
    store.write(
        spec,
        pd.DataFrame(
            {
                "ts_code": ["a"],
                "ann_date": ["20240102"],
                "float_date": ["20250102"],
                "holder_name": ["A"],
                "share_type": ["type"],
                "float_share": [1.0],
            }
        ),
    )
    service = DataIngestionService(load_settings("config/default.yaml"), store=store)
    monkeypatch.setattr(store, "read_dataset", _forbid_history)
    monkeypatch.setattr(service, "_get_client", _forbid_history)
    result = service.update(("share_float",), end_date="20240102")
    assert result[0].skipped and result[0].message == "already up to date"


def test_parquet_store_is_idempotent_by_primary_key(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("daily")
    frame = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": ["20240102"],
            "open": [10.0],
            "high": [11.0],
            "low": [9.5],
            "close": [10.5],
            "vol": [100.0],
        }
    )

    store.write(spec, frame)
    store.write(spec, frame)

    stored = store.read_dataset(spec)
    assert len(stored) == 1
    assert store.status(spec).partitions == 1


def test_validator_detects_duplicate_primary_keys(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("stock_basic")
    path = tmp_path / "stock_basic" / "snapshot=latest"
    path.mkdir(parents=True)
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "symbol": ["000001", "000001"],
            "name": ["Ping An", "Ping An"],
            "list_date": ["19910403", "19910403"],
        }
    ).to_parquet(path / "data.parquet", index=False)

    result = DataValidator(store).validate_dataset(spec)

    assert result.ok is False
    assert result.status == "invalid"
    assert any("primary key" in error for error in result.errors)


def test_validator_accepts_valid_non_empty_required_dataset(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("stock_basic")
    store.write(
        spec,
        pd.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "symbol": ["000001"],
                "name": ["Ping An"],
                "list_date": ["19910403"],
            }
        ),
    )

    result = DataValidator(store).validate_dataset(spec)

    assert result.ok is True
    assert result.status == "valid"
    assert result.errors == ()


def test_validator_fails_missing_required_dataset(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("stock_basic")

    result = DataValidator(store).validate_dataset(spec)

    assert result.ok is False
    assert result.status == "missing"
    assert result.errors == ("required dataset is not downloaded",)


def test_validator_fails_empty_required_dataset(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("stock_basic")
    path = tmp_path / "stock_basic" / "snapshot=latest"
    path.mkdir(parents=True)
    pd.DataFrame(columns=list(spec.required_columns)).to_parquet(path / "data.parquet", index=False)

    result = DataValidator(store).validate_dataset(spec)

    assert result.ok is False
    assert result.status == "empty"
    assert result.errors == ("required dataset is empty",)


def test_validator_skips_missing_optional_dataset(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("fund_basic")

    result = DataValidator(store).validate_dataset(spec)

    assert spec.optional is True
    assert result.ok is True
    assert result.status == "skipped_optional"
    assert result.errors == ()
    assert any("optional dataset is not downloaded" in warning for warning in result.warnings)


def test_validator_fails_when_any_required_dataset_fails(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    stock_basic = get_dataset_spec("stock_basic")
    store.write(
        stock_basic,
        pd.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "symbol": ["000001"],
                "name": ["Ping An"],
                "list_date": ["19910403"],
            }
        ),
    )

    results = DataValidator(store).validate_all(("stock_basic", "daily", "fund_basic"))

    assert [result.status for result in results] == ["valid", "missing", "skipped_optional"]
    assert not all(result.ok for result in results)


def test_validator_warns_on_missing_open_trading_days(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    trade_cal = get_dataset_spec("trade_cal")
    daily = get_dataset_spec("daily")
    store.write(
        trade_cal,
        pd.DataFrame(
            {
                "exchange": ["SSE", "SSE"],
                "cal_date": ["20240102", "20240103"],
                "is_open": [1, 1],
            }
        ),
    )
    store.write(
        daily,
        pd.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "trade_date": ["20240102"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.5],
                "close": [10.5],
                "vol": [100.0],
            }
        ),
    )

    result = DataValidator(store).validate_dataset(daily)

    assert result.ok is True
    assert any("missing 1 open trading days" in warning for warning in result.warnings)


def test_validator_warns_invalid_daily_ohlc_cleaning_policy(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    trade_cal = get_dataset_spec("trade_cal")
    daily = get_dataset_spec("daily")
    store.write(
        trade_cal,
        pd.DataFrame(
            {
                "exchange": ["SSE", "SSE"],
                "cal_date": ["20140618", "20240102"],
                "is_open": [1, 1],
            }
        ),
    )
    store.write(
        daily,
        pd.DataFrame(
            {
                "ts_code": ["920489.BJ", "000001.SZ"],
                "trade_date": ["20140618", "20240102"],
                "open": [10.88, 10.0],
                "high": [10.88, 10.0],
                "low": [10.88, 10.0],
                "close": [10.81, 9.9],
                "vol": [410.0, 100.0],
            }
        ),
    )

    result = DataValidator(store).validate_dataset(daily)

    assert result.ok is True
    assert any("pre-2020 invalid OHLC" in warning for warning in result.warnings)
    assert any("post-2020 invalid OHLC" in warning for warning in result.warnings)


def test_validator_classifies_stk_limit_special_values(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    stk_limit = get_dataset_spec("stk_limit")
    suspend_d = get_dataset_spec("suspend_d")
    store.write(
        suspend_d,
        pd.DataFrame(
            {
                "ts_code": ["601607.SH"],
                "trade_date": ["20100204"],
                "suspend_type": ["S"],
            }
        ),
    )
    store.write(
        stk_limit,
        pd.DataFrame(
            {
                "ts_code": ["920092.BJ", "601607.SH", "000001.SZ"],
                "trade_date": ["20211115", "20100204", "20240102"],
                "up_limit": [99999.99, 0.0, 11.0],
                "down_limit": [0.0, 0.0, 9.0],
            }
        ),
    )

    result = DataValidator(store).validate_dataset(stk_limit)

    assert result.ok is True
    assert any("no-price-limit sentinel" in warning for warning in result.warnings)
    assert any("suspended zero-limit rows" in warning for warning in result.warnings)


def test_suspend_string_columns_have_stable_parquet_schema_across_partitions(tmp_path) -> None:
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("suspend_d")
    store.write(
        spec,
        pd.DataFrame(
            {
                "ts_code": ["839680.BJ"],
                "trade_date": ["20250131"],
                "suspend_timing": [None],
                "suspend_type": ["S"],
            }
        ),
    )
    store.write(
        spec,
        pd.DataFrame(
            {
                "ts_code": ["839680.BJ"],
                "trade_date": ["20250203"],
                "suspend_timing": ["09:30"],
                "suspend_type": ["R"],
            }
        ),
    )
    files = sorted(store.dataset_dir(spec).glob("**/*.parquet"))

    timing_types = [
        pq.ParquetFile(path).schema_arrow.field("suspend_timing").type for path in files
    ]
    assert timing_types[0] == timing_types[1]
    assert pa.types.is_string(timing_types[0]) or pa.types.is_large_string(timing_types[0])
    glob = store.dataset_dir(spec) / "**" / "*.parquet"
    with duckdb.connect() as connection:
        rows = connection.execute(
            "SELECT count(*) FROM read_parquet(?, hive_partitioning=false)",
            [glob.as_posix()],
        ).fetchone()
    assert rows == (2,)
