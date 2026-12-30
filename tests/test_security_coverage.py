import json

import pandas as pd
import pytest

from ashare_quant import cli
from ashare_quant.config import load_settings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.quality_logging import append_validation_results, quality_log_path
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.validation import DataValidator


@pytest.fixture
def market(tmp_path, monkeypatch):
    settings = load_settings("config/default.yaml")
    settings.paths.runs = tmp_path / "runs"
    settings.paths.runs.mkdir()
    (settings.paths.runs / ".production.lock").touch()
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    store = ParquetDataStore(tmp_path / "raw")
    days = ["20261228", "20261229", "20261230"]
    store.write(
        get_dataset_spec("trade_cal"), pd.DataFrame(dict(cal_date=days, exchange="SSE", is_open=1))
    )
    frame = pd.DataFrame(
        [
            dict(ts_code=c, trade_date=d, open=10, high=11, low=9, close=10, vol=20)
            for d in days[:2]
            for c in ("000001.SZ", "430017.BJ")
        ]
    )
    store.write(get_dataset_spec("daily"), frame)
    return store, [
        "data",
        "--storage-root",
        str(store.root),
        "coverage",
        "--start-date",
        days[0],
        "--end-date",
        days[1],
    ]


def test_equal_totals_alias_and_wrong_day(market, capsys):
    store, args = market
    frame = pd.DataFrame(
        dict(
            ts_code=["000001.SZ", "920017.BJ", "000003.SZ", "920017.BJ"],
            trade_date=["20261228"] * 2 + ["20261229"] * 2,
            turnover_rate=1,
            pe=2,
            pb=3,
        )
    )
    store.write(get_dataset_spec("daily_basic"), frame)
    assert cli.main([*args, "--dataset", "daily_basic"]) == 1
    first, second = json.loads(capsys.readouterr().out)["coverage"]
    assert first["coverage"] == 1 and first["severity"] == "OK"
    assert second["matched"] == 1 and second["extra"] == 1
    assert second["missing_sample"] == ["000001.SZ"] and second["severity"] == "CRITICAL"
    results = DataValidator(store, cutoff="20261229").validate_all(("daily", "daily_basic"))
    assert all(r.ok for r in results)
    assert not any("open trading days" in w for w in results[0].warnings)
    assert any("reference=daily_basic" in w and "000003.SZ" in w for w in results[0].warnings)
    assert any("SECURITY_COVERAGE" in w and "20261229" in w for w in results[1].warnings)
    logs = store.root.parent / "quality"
    append_validation_results(logs, results)
    events = [json.loads(line) for line in quality_log_path(logs).read_text().splitlines()]
    assert any(row["severity"] == "critical" and "missing=1" in row["message"] for row in events)


def test_closed_cutoff_does_not_hide_last_open_day(market):
    store, _ = market
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame([dict(cal_date="20261230", exchange="SSE", is_open=0)]),
    )
    store.write(
        get_dataset_spec("stk_factor"),
        pd.DataFrame([dict(trade_date="20261229", ts_code="000001.SZ")]),
    )
    (result,) = DataValidator(store, cutoff="20261230").validate_all(("stk_factor",))
    assert any("SECURITY_COVERAGE CRITICAL" in w and "20261229" in w for w in result.warnings)
    (result,) = DataValidator(store, cutoff="20261231").validate_all(("stk_factor",))
    assert any("UNVERIFIED" in w for w in result.warnings)


def test_margin_uses_eligibility_not_quote_universe(market, capsys):
    store, args = market
    securities = pd.DataFrame(
        dict(
            trade_date="20261228",
            exchange="SSE",
            name="fixture",
            ts_code=[f"600{i:03d}.SH" for i in range(100)],
        )
    )
    store.write(get_dataset_spec("margin_secs"), securities)
    store.write(get_dataset_spec("margin_detail"), securities.iloc[:-1][["ts_code", "trade_date"]])
    assert cli.main([*args, "--dataset", "margin_detail"]) == 1
    day1, day2 = json.loads(capsys.readouterr().out)["coverage"]
    assert day1["coverage"] == 0.99 and day1["severity"] == "WARNING"
    assert day1["missing_sample"] == ["600099.SH"] and day1["expected"] == 100
    assert day2["severity"] == "UNVERIFIED" and day2["expected"] == 0


def test_alias_collision_is_not_coverage(market, capsys):
    store, args = market
    store.write(
        get_dataset_spec("stk_factor"),
        pd.DataFrame(dict(trade_date="20261228", ts_code=["430017.BJ", "920017.BJ"])),
    )
    assert cli.main([*args, "--dataset", "stk_factor"]) == 2
    assert "ambiguous security" in capsys.readouterr().err


def test_price_bins_are_not_securities(market, capsys):
    store, args = market
    spec = get_dataset_spec("cyq_chips")
    store.write(
        spec,
        pd.DataFrame(
            dict(
                trade_date="20261228", ts_code="000001.SZ", price=[10.0, 11.0], percent=[60.0, 40.0]
            )
        ),
    )
    assert cli.main([*args, "--dataset", "cyq_chips"]) == 1
    first, second = json.loads(capsys.readouterr().out)["coverage"]
    assert first["matched"] == 1 and first["expected"] == 2
    assert second["coverage"] == 0 and second["missing"] == 2


def test_missing_calendar_or_reference_not_success(market, capsys):
    _, args = market
    args[-1] = "20261230"
    assert cli.main([*args, "--dataset", "stk_factor"]) == 1
    last = json.loads(capsys.readouterr().out)["coverage"][-1]
    assert last["severity"] == "UNVERIFIED" and last["coverage"] is None
    args[-1] = "20261231"
    assert cli.main([*args, "--dataset", "stk_factor"]) == 2
    assert "trade_cal" in capsys.readouterr().err


def test_sparse_events_are_not_dense_feeds(market):
    store, args = market
    store.write(
        get_dataset_spec("repurchase"),
        pd.DataFrame([dict(ts_code="000001.SZ", ann_date="20261228")]),
    )
    result = DataValidator(store).validate_dataset(get_dataset_spec("repurchase"))
    assert result.ok and any("SOURCE_COMPLETENESS_UNVERIFIED" in w for w in result.warnings)
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([*args, "--dataset", "repurchase"])
