"""Source-scale reconciliation at the prospective observation boundary."""

from __future__ import annotations

import pandas as pd
import pytest
from tests.test_performance_observation import automatic_observation_fixture

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.monitoring.performance_observation.adjustment import (
    ADJUSTMENT_CONFLICT,
    adjustment_conflicts,
    quarantine_adjustments,
)
from ashare_quant.monitoring.performance_observation.storage import read_observation_artifact


def _quotes():
    daily = pd.DataFrame(
        {
            "ts_code": ["A"] * 5,
            "trade_date": ["20240102", "20240103", "20240105", "20240108", "20240109"],
            "close": [10.0, 10.0, 5.12, 5.12, 5.15],
            "pre_close": [10.0, 10.0, 5.0, 5.12, 5.12],
        }
    )
    factors = daily[["ts_code", "trade_date"]].assign(adj_factor=[1.0, 1.0, 2.0, 1.0, 1.0])
    return daily, factors


def _keys():
    return pd.DataFrame(
        {
            "ts_code": ["A", "A", "A"],
            "entry_date": ["20240103", "20240105", "20240108"],
            "exit_date": ["20240105", "20240108", "20240109"],
        },
        index=[8, 1, 8],
    )


def test_check_consecutive_quotes_in_open_left_interval_and_keep_prediction_order():
    daily, factors = _quotes()
    keys = _keys()
    result = adjustment_conflicts(keys, daily.iloc[::-1], factors)
    pd.testing.assert_series_equal(result, pd.Series([False, True, False], index=keys.index))
    # Entry and exit are on the same nominal scale, but the chain still breaks.
    assert adjustment_conflicts(keys.iloc[:1].assign(exit_date="20240109"), daily, factors).all()
    factors.loc[4, "adj_factor"] = 10
    assert adjustment_conflicts(keys, daily, factors).tolist() == [False, True, True]
    assert adjustment_conflicts(pd.DataFrame(), daily, factors).empty


def test_tick_and_factor_rounding_are_allowed_but_a_delayed_factor_is_not():
    daily, factors = _quotes()
    keys = _keys().iloc[0:1]
    # 10 / 3 rounded to cents. The reference has changed and the factor agrees.
    daily.loc[2, "pre_close"] = 3.33
    factors.loc[2, "adj_factor"] = 3.0001
    assert not adjustment_conflicts(keys, daily, factors).any()
    factors.loc[2, "adj_factor"] = 1.0
    assert adjustment_conflicts(keys, daily, factors).all()
    # A missing reference cell must not disable the test for this snapshot.
    daily.loc[2, "pre_close"] = None
    assert adjustment_conflicts(keys, daily, factors).all()


def test_missing_endpoints_invalid_scale_and_conflicting_source_keys():
    daily, factors = _quotes()
    keys = _keys().iloc[0:1]
    for row in (1, 2):
        assert adjustment_conflicts(keys, daily.drop(index=row), factors).all()
        assert adjustment_conflicts(keys, daily, factors.drop(index=row)).all()
    with pytest.raises(DataValidationError, match="duplicate adjustment evidence"):
        adjustment_conflicts(keys, daily, pd.concat([factors, factors]))
    legacy = daily.drop(columns="pre_close")
    assert adjustment_conflicts(_keys(), legacy, factors).tolist() == [True, True, False]
    assert adjustment_conflicts(keys.assign(exit_date="20240109"), legacy, factors).all()


def test_quarantine_only_conflicted_available_labels_then_rank_remaining_cross_section():
    daily, factors = _quotes()
    daily = pd.concat([daily, daily.assign(ts_code="B")], ignore_index=True)
    factors = pd.concat([factors, factors.assign(ts_code="B", adj_factor=1.0)], ignore_index=True)
    labels = pd.DataFrame(
        {
            "ts_code": ["A", "B", "C"],
            "trade_date": ["20240103"] * 3,
            "horizon": [1] * 3,
            "entry_date": ["20240105"] * 3,
            "exit_date": ["20240108"] * 3,
            "entry_price": [10.24, 5.12, None],
            "exit_price": [5.12, 5.12, None],
            "stock_forward_ret": [-0.5, 0.0, None],
            "benchmark_forward_ret": [0.01, 0.01, None],
            "future_excess_ret": [-0.51, -0.01, None],
            "future_rank_pct": [0.5, 1.0, None],
            "future_quantile": [2, 4, None],
            "is_label_available": [True, True, False],
            "label_unavailable_reason": ["", "", "missing_exit_price"],
        }
    )
    original = labels.copy()
    result = quarantine_adjustments(labels, daily, factors, quantile_buckets=3)
    pd.testing.assert_frame_equal(labels, original)
    assert result.loc[0, "entry_price":"future_quantile"].isna().all()
    assert result["is_label_available"].tolist() == [False, True, False]
    assert result["label_unavailable_reason"].tolist() == [
        ADJUSTMENT_CONFLICT,
        "",
        "missing_exit_price",
    ]
    assert result.loc[1, "future_quantile"] == 2
    assert result.loc[1, "future_excess_ret"] == -0.01
    pd.testing.assert_frame_equal(quarantine_adjustments(result, daily, factors), result)


def test_observation_service_freezes_conflict_and_retains_every_model_key(tmp_path, monkeypatch):
    service, sessions, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    daily_path = tmp_path / "raw/daily/year=2024/month=01/data.parquet"
    daily = pd.read_parquet(daily_path)
    daily["pre_close"] = daily.groupby("ts_code")["close"].shift()
    daily.to_parquet(daily_path, index=False)
    result = service.run(sessions[6])
    loaded = read_observation_artifact(result.output_dir)
    assert loaded is not None
    observations = loaded[0]
    assert len(observations) == 6
    flagged = observations.ts_code.eq("000001.SZ")
    assert flagged.sum() == 3
    assert observations.loc[flagged, "label_status"].eq(ADJUSTMENT_CONFLICT).all()
    assert observations.loc[flagged, "future_excess_ret"].isna().all()
    assert observations.loc[~flagged, "label_status"].eq("available").all()
    assert service.run(sessions[6]).idempotent


def test_rehashed_return_cannot_replace_frozen_price_replay(tmp_path, monkeypatch):
    import json

    from ashare_quant.models.shadow.storage import file_sha256
    from ashare_quant.monitoring.performance_observation.label_inputs import _label_hash
    from ashare_quant.monitoring.performance_observation.storage import (
        logical_observation_hash,
        observation_source_identity,
        source_content_hash,
    )
    from ashare_quant.utils.manifest import atomic_write_json

    service, sessions, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    result = service.run(sessions[6])
    m = json.loads(result.manifest_path.read_text())
    path = result.output_dir / "sources" / "labels.parquet"
    labels = pd.read_parquet(path)
    rows_path = result.output_dir / "observation.parquet"
    rows = pd.read_parquet(rows_path)
    for frame in (labels, rows):
        frame.loc[frame.ts_code.eq("000001.SZ"), "future_excess_ret"] += 0.125
    labels.to_parquet(path, index=False)
    rows.to_parquet(rows_path, index=False)
    m["label_generation"]["input_hashes"]["labels"] = source_content_hash(labels)
    m["source_file_hashes"]["labels"] = file_sha256(path)
    m["parquet_file_sha256"] = file_sha256(rows_path)
    m["observation_hash"] = logical_observation_hash(rows)
    m["label_hash"] = _label_hash(labels)
    m["source_identity_hash"] = observation_source_identity(m)
    atomic_write_json(result.manifest_path, m)
    with pytest.raises(DataValidationError, match="frozen price replay"):
        service.run(sessions[6])


@pytest.mark.parametrize(("offset", "policy"), [(6, None), (7, "unknown")])
def test_rehashed_invalid_policy_blocks_even_an_empty_batch(tmp_path, monkeypatch, offset, policy):
    import json

    from ashare_quant.monitoring.performance_observation.storage import observation_source_identity
    from ashare_quant.utils.manifest import atomic_write_json

    service, sessions, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    service.run(sessions[6])
    result = service.run(sessions[offset])
    assert (result.observation_rows == 0) == (offset == 7)
    manifest = json.loads(result.manifest_path.read_text())
    manifest["label_generation"]["adjustment_policy"] = policy
    manifest["source_identity_hash"] = observation_source_identity(manifest)
    atomic_write_json(result.manifest_path, manifest)
    with pytest.raises(DataValidationError, match="unsupported adjustment chain policy"):
        service.run(sessions[offset])
