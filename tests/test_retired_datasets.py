"""Retirement applies to new work, not to historical schema resolution."""

import pandas as pd
import pytest
from scripts.data_checks.board_history import GROUPS

from ashare_quant import cli
from ashare_quant.config import AppSettings
from ashare_quant.data.board_backfill import backfill_boards
from ashare_quant.data.board_rankings import capture_ranking
from ashare_quant.data.datasets import ALL_DATASETS, OPTIONAL_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.research_transport import BoardBackfillTransport, ResearchTransport
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.tushare_client import TushareClient, TushareClientConfig
from ashare_quant.orchestration import scheduler

ARCHIVE = ("dc_index", "dc_daily", "dc_member", "dc_hot", "moneyflow_ind_dc")
DAY = "20261225"


def test_active_inventories_exclude_only_eastmoney():
    from ashare_quant.data.datasets import DATASET_SPECS

    assert set(DATASET_SPECS) - set(ALL_DATASETS) == set(ARCHIVE)
    assert not set(ARCHIVE).intersection(OPTIONAL_DATASETS)
    assert scheduler.ALL_DATASETS == ALL_DATASETS
    assert {"moneyflow", "moneyflow_cnt_ths", "concept_detail"} <= set(ALL_DATASETS)
    assert get_dataset_spec("concept_detail").endpoint == "ths_member"
    assert set(GROUPS) == {"light", "ts_member", "tdx_member"}
    assert set().union(*GROUPS.values()) == {
        name for name in ALL_DATASETS if get_dataset_spec(name).fetch_mode == "board_day"
    }
    parser = cli.build_parser()
    for command in ("init", "update", "validate", "gaps"):
        args = parser.parse_args(["data", command, "--all-datasets"])
        assert cli.selected_datasets(args) == ALL_DATASETS
    for name in ARCHIVE:
        assert get_dataset_spec(name).optional
        args = parser.parse_args(["data", "validate", "--dataset", name])
        assert cli.selected_datasets(args) == (name,)


@pytest.mark.parametrize("name", ARCHIVE)
def test_retired_import_cannot_create_or_change_partitions(name, tmp_path):
    store = ParquetDataStore(tmp_path)
    spec = get_dataset_spec(name)
    with pytest.raises(DataValidationError, match="retired"):
        store.write(spec, pd.DataFrame([dict.fromkeys(spec.required_columns, DAY)]))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ARCHIVE)
def test_retired_rejected_before_mixed_batch_can_touch_calendar_or_provider(name, tmp_path):
    svc = DataIngestionService(AppSettings(), ParquetDataStore(tmp_path), client=object())
    batch = ("ths_daily", name)
    with pytest.raises(DataValidationError, match=name):
        svc.init(batch, DAY, DAY)
    with pytest.raises(DataValidationError, match=name):
        svc.update(batch, DAY, repair_gaps=True)
    with pytest.raises(DataValidationError, match=name):
        svc.repair_gaps(batch, DAY, DAY)
    if name.startswith("dc_"):
        with pytest.raises(DataValidationError, match=name):
            backfill_boards(svc, batch, DAY, DAY, execute=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ARCHIVE)
def test_retired_denied_before_lock_retries_and_direct_https(name, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected lock, writer or transport")

    monkeypatch.setattr(cli, "run_production_cli_command", unexpected)
    monkeypatch.setattr("ashare_quant.data.research_transport._post", unexpected)
    for command in ("init", "update"):
        assert cli.main(["data", command, "--dataset", "daily", "--dataset", name]) == 2
        assert name in capsys.readouterr().err
    transport = BoardBackfillTransport if name.startswith("dc_") else ResearchTransport
    api = transport("fixture")
    client = TushareClient(token="fixture", config=TushareClientConfig(2, 60, 0, 0, 0), api=api)
    with pytest.raises(DataValidationError, match=name):
        client.query(name, trade_date=DAY)
    assert client.stats.total == 0
    with pytest.raises(DataValidationError, match=name):
        getattr(api, name)(trade_date=DAY, limit=1, offset=0)


def test_retired_ranking_cannot_be_captured(tmp_path, monkeypatch):
    monkeypatch.setattr(DataIngestionService, "_get_client", lambda _: pytest.fail("provider"))
    with pytest.raises(DataValidationError, match="dc_hot"):
        capture_ranking(AppSettings(), tmp_path, "dc_hot", DAY, "人气榜", allow_network=True)
    assert not list(tmp_path.iterdir())
