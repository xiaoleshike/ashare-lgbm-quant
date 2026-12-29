from __future__ import annotations

import hashlib
import socket
from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ashare_quant.data import bounded_scan
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.share_float_observations import capture_observations
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.validation import DataValidator


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("network is forbidden")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket, "create_connection", reject)


def _write(store, spec, frame, number=0, statistics=True):
    path = store.dataset_dir(spec) / f"part{number}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = (
        frame if isinstance(frame, pa.Table) else pa.Table.from_pandas(frame, preserve_index=False)
    )
    pq.write_table(table, path, write_statistics=statistics, row_group_size=2)
    return path


def _forbid(*args, **kwargs):
    raise AssertionError("unbounded read is forbidden")


@pytest.mark.parametrize("statistics", [True, False])
@pytest.mark.parametrize(
    "kind",
    [
        "null_integer",
        "missing_column",
        "signed_zero",
        "large_integer",
        "mixed",
        "nullable_large_integer",
    ],
)
def test_primary_key_equality_matches_whole_frame(tmp_path, monkeypatch, statistics, kind):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("cyq_chips")
    if kind == "null_integer":
        frames = [
            pa.table({"price": pa.array([1, None, 1, 2], type=pa.int64())}),
            pa.table({"price": [1, 3]}),
        ]
    elif kind == "missing_column":
        frames = [pd.DataFrame({"price": [1, 2]}), pd.DataFrame({"other": [1, 2]})]
    elif kind == "signed_zero":
        frames = [pd.DataFrame({"price": [-0.0]}), pd.DataFrame({"price": [0.0]})]
    elif kind == "large_integer":
        frames = [pd.DataFrame({"price": [2**60, 2**60 + 1]}), pd.DataFrame({"price": [2**60]})]
    elif kind == "nullable_large_integer":
        frames = [
            pd.DataFrame({"price": pd.Series([2**60, None, 2**60 + 1], dtype="Int64")}),
            pd.DataFrame({"price": pd.Series([2**60 + 1], dtype="Int64")}),
        ]
    else:
        frames = [
            pd.DataFrame({"price": [1, 2**60, 2**60 + 1]}),
            pd.DataFrame({"price": ["1", "2"]}),
            pd.DataFrame({"price": [1.0]}),
        ]
    for number, frame in enumerate(frames):
        if not isinstance(frame, pa.Table):
            frame = pa.Table.from_pandas(frame, preserve_index=False)
        frame = frame.append_column("ts_code", pa.array(["a"] * len(frame)))
        frame = frame.append_column("trade_date", pa.array(["20240102"] * len(frame)))
        frame = frame.append_column("percent", pa.array([1.0] * len(frame)))
        _write(store, spec, frame, number, statistics)
    expected = store.read_dataset(spec)
    duplicates = int(expected.duplicated(subset=list(spec.primary_key)).sum())
    monkeypatch.setattr(bounded_scan, "BATCH_ROWS", 2)
    monkeypatch.setattr(store, "read_dataset", _forbid)
    result = DataValidator(store).validate_dataset(spec)
    assert result.errors == (
        (f"primary key is not unique; duplicate rows={duplicates}",) if duplicates else ()
    )


@pytest.mark.parametrize(
    "values", [[], [None, None], [20240102, None, 20240101], ["20240102", None, "20240101"]]
)
@pytest.mark.parametrize("statistics", [True, False])
def test_status_date_null_empty_parity(tmp_path, monkeypatch, values, statistics):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("daily")
    _write(store, spec, pd.DataFrame({"trade_date": values}), statistics=statistics)
    expected = store.read_dataset(spec)
    monkeypatch.setattr(bounded_scan, "BATCH_ROWS", 1)
    monkeypatch.setattr(store, "read_dataset", _forbid)
    result = store.status(spec)
    assert result.rows == len(expected)
    assert result.min_date == (
        str(expected.trade_date.astype(str).min()) if len(expected) else None
    )
    assert result.max_date == (
        str(expected.trade_date.astype(str).max()) if len(expected) else None
    )


def test_status_uses_footers_or_only_date_projection(tmp_path, monkeypatch):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("daily")
    frame = pd.DataFrame({"trade_date": ["20240102", "20240101"], "unused": [1, 2]})
    _write(store, spec, frame)
    original = pq.ParquetFile.iter_batches
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", _forbid)
    assert store.max_date(spec) == "20240102"
    _write(store, spec, frame, statistics=False)
    calls = []

    def batches(self, *args, **kwargs):
        calls.append(kwargs)
        assert kwargs["columns"] == ["trade_date"]
        assert kwargs["batch_size"] <= bounded_scan.BATCH_ROWS
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", batches)
    assert store.max_date(spec) == "20240102"
    assert calls


@pytest.mark.parametrize("statistics", [True, False])
def test_gap_scan_skips_nullable_integer_payload(tmp_path, monkeypatch, statistics):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("limit_list_d")
    path = store.dataset_dir(spec) / "year=2026/month=12/data.parquet"
    path.parent.mkdir(parents=True)
    table = pa.table(
        {
            "trade_date": ["20261224", "20261225", "20261225"],
            "ts_code": ["000001.SZ", "000002.SZ", "000003.SZ"],
            "limit": ["D", "U", "Z"],
            "limit_times": pa.array([2, 1, None], type=pa.int64()),
        }
    )
    pq.write_table(table, path, write_statistics=statistics, row_group_size=2)
    original = pq.ParquetFile.iter_batches
    reads = []

    def batches(self, *args, **kwargs):
        reads.append(kwargs["columns"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", batches)
    monkeypatch.setattr(bounded_scan, "BATCH_ROWS", 1)
    assert store.present_dates(spec, "20261225", "20261225") == {"20261225"}
    assert reads == [["trade_date"]]

    # The validator still needs the full schema, and full reads retain the null.
    scan = bounded_scan.ParquetScan([path], spec, ["trade_date"])
    assert scan.columns == table.column_names
    with pytest.raises(DataValidationError, match="outside scan projection"):
        next(scan.frames(["limit_times"]))
    full = pd.concat(bounded_scan.ParquetScan([path], spec).frames(), ignore_index=True)
    pd.testing.assert_frame_equal(full, table.to_pandas())


def _observations():
    return pd.DataFrame(
        {
            "ts_code": ["a", "a"],
            "ann_date": ["20240102"] * 2,
            "float_date": ["20250102"] * 2,
            "holder_name": ["A"] * 2,
            "share_type": ["type"] * 2,
            "float_share": [1.0, 2.0],
        }
    )


@pytest.mark.parametrize("legacy", [True, False])
def test_share_float_incremental_watermark_does_not_run_observation_audit(
    tmp_path, monkeypatch, legacy
):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("share_float")
    raw = _observations()
    _write(store, spec, raw if legacy else capture_observations(raw), 99, statistics=False)
    monkeypatch.setattr(bounded_scan, "observation_buckets", _forbid)
    assert store.max_date(spec) == "20240102"


@pytest.mark.parametrize("legacy", [True, False])
def test_share_float_complete_groups_span_batches(tmp_path, monkeypatch, legacy):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("share_float")
    raw = _observations()
    frame = pd.concat([raw, raw]) if legacy else capture_observations(raw)
    path = _write(store, spec, frame)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(bounded_scan, "BATCH_ROWS", 1)
    monkeypatch.setattr(store, "read_dataset", _forbid)
    monkeypatch.setattr(pd, "read_parquet", _forbid)
    assert store.status(spec).rows == 2
    result = DataValidator(store).validate_dataset(spec)
    assert result.ok
    assert result.warnings == (
        "share_float AMBIGUOUS business identities=1; observations=2; all variants retained, "
        "not resolved economic events; do not sum or select a winner",
        "share_float includes legacy observations with unknown requests",
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("duplicate", [True, False])
def test_share_float_cross_file_identity_checks(tmp_path, monkeypatch, duplicate):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("share_float")
    raw = _observations()
    _write(store, spec, capture_observations(raw.iloc[:1]), 0)
    _write(store, spec, capture_observations(raw.iloc[:1] if duplicate else raw.iloc[1:]), 1)
    monkeypatch.setattr(bounded_scan, "BATCH_ROWS", 1)
    assert store.status(spec).rows == 2
    result = DataValidator(store).validate_dataset(spec)
    assert not result.ok
    assert result.errors[-1] == (
        "share_float duplicate observation hash"
        if duplicate
        else "share_float identity ambiguity annotation mismatch"
    )


def test_share_float_audit_combines_month_buckets_without_losing_counts(tmp_path):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("share_float")
    raw = _observations()
    _write(store, spec, pd.concat([raw, raw.assign(ann_date="20240202")]), 99)
    status = store.status(spec)
    assert (status.rows, status.min_date, status.max_date) == (4, "20240102", "20240202")
    result = DataValidator(store).validate_dataset(spec)
    assert result.ok
    assert "business identities=2; observations=4" in result.warnings[0]


def test_share_float_more_than_250000_rows_is_not_rejected(tmp_path, monkeypatch):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("share_float")
    path = store.dataset_dir(spec) / "large.parquet"
    path.parent.mkdir(parents=True)
    table = pa.Table.from_pandas(
        pd.concat([_observations()] * 1250, ignore_index=True), preserve_index=False
    )
    with pq.ParquetWriter(path, table.schema) as writer:
        for _ in range(100):
            writer.write_table(table)
        writer.write_table(table.slice(0, 1))
    monkeypatch.setattr(store, "read_dataset", _forbid)
    monkeypatch.setattr(pd, "read_parquet", _forbid)
    assert store.status(spec).rows == 2
    assert DataValidator(store).validate_dataset(spec).ok


def test_missing_columns_are_not_misclassified_empty(tmp_path):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("stock_basic")
    _write(store, spec, pd.DataFrame({"unrelated": [1]}))
    result = DataValidator(store).validate_dataset(spec)
    assert result.status == "invalid"
    assert result.errors == (
        "missing required columns: ['ts_code', 'symbol', 'name', 'list_date']",
        "missing primary-key columns: ['ts_code']",
    )


def test_key_bucket_uses_actual_dates_not_partition_paths(tmp_path, monkeypatch):
    store = ParquetDataStore(tmp_path)
    spec = replace(get_dataset_spec("cyq_chips"), uses_trade_calendar=False)
    frame = pd.DataFrame(
        {
            "ts_code": ["a", "a"],
            "trade_date": ["20240102", "20250102"],
            "price": [1.0, 1.0],
            "percent": [1, 2],
        }
    )
    _write(store, spec, frame, 0)
    _write(store, spec, frame, 99)
    monkeypatch.setattr(bounded_scan, "BATCH_ROWS", 1)
    result = DataValidator(store).validate_dataset(spec)
    assert result.errors == ("primary key is not unique; duplicate rows=2",)


@pytest.mark.parametrize(
    "values",
    [
        pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02 12:00:00.001"], format="mixed")),
        pd.Series(["20240101", "20240102", None], dtype="category"),
    ],
)
def test_status_timestamp_and_dictionary_dates_match_pandas(tmp_path, monkeypatch, values):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("daily")
    _write(store, spec, pd.DataFrame({"trade_date": values}), statistics=False)
    expected = store.read_dataset(spec).trade_date.astype(str)
    monkeypatch.setattr(bounded_scan, "BATCH_ROWS", 1)
    monkeypatch.setattr(store, "read_dataset", _forbid)
    actual = store.status(spec)
    assert (actual.min_date, actual.max_date) == (str(expected.min()), str(expected.max()))


def test_calendar_and_suspension_checks_are_bounded_and_keep_global_counts(tmp_path, monkeypatch):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec("stk_limit")
    _write(
        store,
        spec,
        pd.DataFrame(
            {
                "ts_code": ["a", "b", "b"],
                "trade_date": ["20240102"] * 3,
                "up_limit": [0.0] * 3,
                "down_limit": [0.0] * 3,
            }
        ),
    )
    _write(
        store,
        get_dataset_spec("suspend_d"),
        pd.DataFrame({"ts_code": ["a"], "trade_date": ["20240102"], "suspend_type": ["R"]}),
    )
    _write(
        store,
        get_dataset_spec("trade_cal"),
        pd.DataFrame(
            {
                "exchange": ["SSE"] * 3,
                "cal_date": ["20240102", "20240103", "20240104"],
                "is_open": [1, 1, 0],
            }
        ),
    )
    monkeypatch.setattr(bounded_scan, "BATCH_ROWS", 1)
    monkeypatch.setattr(store, "read_dataset", _forbid)
    result = DataValidator(store).validate_dataset(spec)
    assert result.errors[0] == "primary key is not unique; duplicate rows=1"
    assert "1 zero-limit rows without matching suspend_d records" in result.errors[1]
    assert result.warnings == ("missing 1 open trading days from trade_cal; first=20240103",)


def test_validation_telemetry_and_resource_failure_cleanup(tmp_path, monkeypatch, caplog):
    import logging

    import duckdb

    from ashare_quant.data import validation

    store = ParquetDataStore(tmp_path / "raw")
    spec = get_dataset_spec("stock_basic")
    _write(
        store,
        spec,
        pd.DataFrame({"ts_code": ["a"], "symbol": ["a"], "name": ["A"], "list_date": ["20240101"]}),
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(bounded_scan.tempfile, "tempdir", str(scratch))
    caplog.set_level(logging.INFO, logger=validation.__name__)

    def exhausted(*args, **kwargs):
        raise duckdb.OutOfMemoryException("fixture memory limit")

    monkeypatch.setattr(validation, "append_frame", exhausted)
    result = DataValidator(store).validate_dataset(spec)
    assert result.status == "invalid"
    assert "fixture memory limit" in result.errors[0]
    assert list(scratch.iterdir()) == []
    assert "data validation start dataset=stock_basic" in caplog.text
    assert "data validation end dataset=stock_basic status=invalid" in caplog.text
    assert "elapsed_seconds=" in caplog.text
    assert "rss=" in caplog.text


def test_telemetry_is_optional_off_linux(monkeypatch):
    from ashare_quant.data import validation

    def unavailable(*args, **kwargs):
        raise OSError("no proc filesystem")

    monkeypatch.setattr(validation.Path, "read_text", unavailable)
    assert validation._memory_usage() == "rss=unavailable hwm=unavailable"
