"""Producer boundary for as-of, local-only statement evidence."""

import pandas as pd
import pytest

from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.research.screening.financial import collect_financial

CODE = "600000.SH"
DAY = "20240510"


def _write(root, name, **values):
    row = dict(
        ts_code=CODE,
        ann_date="20240418",
        f_ann_date="20240419",
        end_date="20240331",
        report_type="1",
        update_flag="0",
        comp_type="1",
    )
    ParquetDataStore(root).write(get_dataset_spec(name), pd.DataFrame([{**row, **values}]))


def _notes(root, day=DAY):
    return collect_financial(root, day, (CODE,))[CODE]


def test_local_financial_cutoff_and_corrections(tmp_path):
    _write(tmp_path, "balancesheet", total_assets=100, total_liab=35)
    _write(tmp_path, "cashflow", n_cashflow_act=40)
    _write(tmp_path, "income", n_income=20, f_ann_date="20240430")
    _write(tmp_path, "income", ts_code="600001.SH", n_income=10000)
    delayed = _notes(tmp_path, "20240430")
    assert "同期可核报表 2/3" in delayed and "净利润 未知" in delayed
    first = _notes(tmp_path)
    assert "合并报表 20240331" in first and "资产负债率 35.00%" in first
    assert "经营现金流净流入" in first and "净利润 2.00 倍" in first
    assert "income 披露 20240430 更新标记 0 原公告 20240418" in first
    for value in (10, 5):
        _write(tmp_path, "income", n_income=value, f_ann_date=DAY, update_flag="1")
        assert _notes(tmp_path) == first
    revised = _notes(tmp_path, "20240511")
    assert "income 披露 20240510 更新标记 1" in revised and "净利润 8.00 倍" in revised
    # Correction of an older period must not replace the latest period.
    _write(tmp_path, "income", n_income=8, f_ann_date="20240512", end_date="20231231")
    assert _notes(tmp_path, "20240513") == revised


@pytest.mark.parametrize("bad", ["", None, "20240230", "20240513", "20240301"])
def test_cannot_fall_back_to_earlier_announcement(tmp_path, bad):
    _write(tmp_path, "cashflow", n_cashflow_act=55, f_ann_date=bad)
    assert "经营现金流未知" in _notes(tmp_path)


@pytest.mark.parametrize("amount", [-1, 0, float("inf"), None])
def test_invalid_denominators_and_negative_cashflow(tmp_path, amount):
    _write(tmp_path, "balancesheet", total_assets=amount, total_liab=35)
    _write(tmp_path, "cashflow", n_cashflow_act=-1)
    _write(tmp_path, "income", n_income=amount)
    result = _notes(tmp_path)
    assert "资产负债率 未知" in result and "净利润 未知" in result
    assert "经营现金流净流出" in result


def test_period_type_revision_and_company_scope(tmp_path):
    _write(tmp_path, "balancesheet", total_assets=100, total_liab=60, comp_type="2")
    _write(tmp_path, "income", n_income=10, end_date="20231231")
    _write(tmp_path, "cashflow", n_cashflow_act=20)
    _write(tmp_path, "income", n_income=900, report_type="2")
    result = _notes(tmp_path)
    assert "公司类型不适用" in result and "异期 20231231" in result
    assert "净利润 未知" in result and "资产负债率 未知" in result
    assert "经营现金流未知" in result


def test_same_day_available_revision_flag(tmp_path):
    _write(tmp_path, "cashflow", n_cashflow_act=20)
    _write(tmp_path, "income", n_income=10)
    _write(tmp_path, "income", n_income=20, update_flag="1")
    assert "净利润 1.00 倍" in _notes(tmp_path)


def test_redirected_statement_missing_and_untrusted_version(tmp_path):
    _write(tmp_path, "income", n_income=10, update_flag="untrusted")
    _write(tmp_path, "cashflow", n_cashflow_act=20)
    path = tmp_path / "cashflow/year=2024/month=04/data.parquet"
    path.symlink_to(path.rename(tmp_path / "outside.parquet"))
    result = _notes(tmp_path)
    assert "修订标记未知" in result and "untrusted" not in result
    assert "cashflow 源不可读或缺列" in result and "经营现金流未知" in result


def test_conflicting_revision_and_missing_columns_cannot_supply_ratios(tmp_path):
    _write(tmp_path, "income", n_income=10)
    _write(tmp_path, "cashflow", n_cashflow_act=20)
    _write(tmp_path, "balancesheet", total_assets=100)
    path = tmp_path / "income/year=2024/month=04/data.parquet"
    frame = pd.read_parquet(path)
    pd.concat([frame, frame.assign(n_income=5)], ignore_index=True).to_parquet(path)
    result = _notes(tmp_path)
    assert "balancesheet 源不可读或缺列" in result
    assert "income 同版本冲突" in result and "净利润 未知" in result
    mixed = pd.concat([frame, frame.assign(comp_type="2")], ignore_index=True)
    mixed.to_parquet(path)
    unknown = _notes(tmp_path)
    assert "经营现金流未知" in unknown
    mixed.iloc[::-1].to_parquet(path)
    assert _notes(tmp_path) == unknown


def test_empty_and_stale_statements(tmp_path):
    assert collect_financial(tmp_path, DAY, ()) == {}
    with pytest.raises(DataValidationError):
        _notes(tmp_path, "20240231")
    expected = _notes(tmp_path)
    assert "期间未知" in expected and "0/3" in expected
    _write(tmp_path, "cashflow", n_cashflow_act=20, end_date="20201231")
    assert _notes(tmp_path) == expected
