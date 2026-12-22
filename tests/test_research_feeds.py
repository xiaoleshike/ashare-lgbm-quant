"""Opt-in observations: exercise the actual raw writer, update and read path."""

import pandas as pd
import pytest

from ashare_quant import cli
from ashare_quant.config import load_settings
from ashare_quant.data.datasets import DEFAULT_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError, TusharePermissionError
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.validation import DataValidator

DAY = "20260127"
CODE = "000001.SZ"


class Provider:
    def __init__(self):
        self.calls = []
        self.pages = []

    def query(self, endpoint, **params):
        self.calls.append((endpoint, params))
        page = self.pages.pop(0)
        if isinstance(page, Exception):
            raise page
        return page


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "configure_logging", lambda *_: None)
    settings = load_settings("config/default.yaml")
    settings.paths.runs = tmp_path / "runs"
    settings.paths.data_quality_logs = tmp_path / "logs"
    settings.data.run_baostock_post_ingestion_check = False
    settings.data.tushare_page_size = 2
    provider = Provider()
    store = ParquetDataStore(tmp_path / "raw")
    return DataIngestionService(settings, store, provider), provider, store, settings


def test_stock_st_exact_day_and_bad_page(setup):
    svc, p, store, _ = setup
    spec = get_dataset_spec("stock_st")
    one = dict(ts_code=CODE, name="A", type="ST", type_name="risk", trade_date=DAY)
    full = pd.DataFrame([one, dict(one, ts_code="600000.SH")])
    p.pages = [full, full]
    with pytest.raises(DataValidationError, match="overlap"):
        svc.init((spec.name,), DAY, DAY)
    assert not store.status(spec).exists
    p.pages = [full, full.iloc[:0]]
    svc.init((spec.name,), DAY, DAY)
    assert [x["offset"] for _, x in p.calls] == [0, 2, 0, 2]
    assert p.calls[0][1]["trade_date"] == DAY
    assert store.status(spec).rows == 2
    p.pages = [full.assign(trade_date="20260128")]
    with pytest.raises(DataValidationError, match="date"):
        svc.update((spec.name,), DAY)
    assert store.status(spec).rows == 2


def test_st_weekend_is_publication_not_implementation(setup):
    svc, p, store, _ = setup
    row = dict(ts_code=CODE, pub_date="20260125", imp_date="20260126", st_type="ST")
    p.pages = [pd.DataFrame([row, dict(row, st_type="remove")]), pd.DataFrame(columns=row)]
    svc.init(("st",), "20260125", "20260125")
    assert p.calls[0][1]["pub_date"] == "20260125"
    actual = store.read_dataset(get_dataset_spec("st"))
    assert len(actual) == 2 and set(actual.imp_date) == {"20260126"}
    assert set(actual.source_date) == {"20260125"}


def test_disclosure_cli_versions_and_replay(setup, monkeypatch):
    svc, p, store, settings = setup
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(DataIngestionService, "_get_research_client", lambda _: p)
    spec = get_dataset_spec("disclosure_date")
    args = ["data", "--storage-root", str(store.root)]
    feed = ["--dataset", spec.name, "--end-date", DAY]
    row = dict(
        ts_code=CODE,
        ann_date=DAY,
        end_date="20251231",
        pre_date="20260323",
        actual_date=None,
        modify_date=None,
    )
    p.pages = [
        pd.DataFrame([row]),
        pd.DataFrame([row]),
        pd.DataFrame([dict(row, pre_date="20260330", modify_date="20260201")]),
    ]
    assert cli.main([*args, "init", *feed, "--start-date", DAY]) == 0
    assert "modify_date" in p.calls[0][1]["fields"]
    assert p.calls[0][1]["ann_date"] == DAY
    before = store.read_dataset(spec)
    assert cli.main([*args, "update", *feed]) == 0
    pd.testing.assert_frame_equal(before, store.read_dataset(spec))
    assert cli.main([*args, "update", *feed]) == 0
    after = store.read_dataset(spec)
    assert set(after.pre_date) == {"20260323", "20260330"}
    assert after.source_version.nunique() == 2
    assert after.observed_at_utc.str.endswith("+00:00").all()
    assert after.actual_date.isna().all()
    assert DataValidator(store).validate_dataset(spec).ok


def test_observation_permissions_and_budgets(setup):
    svc, p, store, _ = setup
    assert "st" not in DEFAULT_DATASETS
    with pytest.raises(DataValidationError):
        svc.init(("st",), DAY)
    with pytest.raises(DataValidationError):
        svc.init(("st",), "20100101", DAY)
    assert svc.update(("st",), DAY)[0].skipped and not p.calls
    p.pages = [TusharePermissionError("denied")]
    assert svc.init(("st",), DAY, DAY)[0].skipped
    assert not store.status(get_dataset_spec("st")).exists


def test_promised_page_missing_blocks_write(setup):
    svc, p, store, _ = setup
    full = pd.DataFrame(
        [dict(ts_code=c, trade_date=DAY, type="ST", type_name="risk") for c in (CODE, "000002.SZ")]
    )
    full.attrs["has_more"] = True
    p.pages = [full, pd.DataFrame(columns=full.columns)]
    with pytest.raises(DataValidationError, match="missing promised page"):
        svc.init(("stock_st",), DAY, DAY)
    assert not store.status(get_dataset_spec("stock_st")).exists


@pytest.mark.parametrize("failure", ["drop", "value", "scope", "ordinal", "query"])
def test_recompute_across_batches(setup, monkeypatch, failure):
    svc, p, store, _ = setup
    spec = get_dataset_spec("stock_st")
    monkeypatch.setattr("ashare_quant.data.bounded_scan.BATCH_ROWS", 1)
    full = pd.DataFrame(
        [dict(ts_code=c, trade_date=DAY, type="ST", type_name="risk") for c in (CODE, "000002.SZ")]
    )
    full.attrs["has_more"] = False
    p.pages = [full]
    svc.init((spec.name,), DAY, DAY)
    assert DataValidator(store).validate_dataset(spec).ok
    file = next(store.dataset_dir(spec).rglob("*.parquet"))
    data = pd.read_parquet(file)
    if failure == "drop":
        data = data.iloc[:1]
    else:
        key = {
            "value": "type_name",
            "scope": "source_scope",
            "ordinal": "source_ordinal",
            "query": "source_query",
        }[failure]
        data.loc[1, key] = 2 if failure == "ordinal" else "changed"
    data.to_parquet(file, index=False)
    assert not DataValidator(store).validate_dataset(spec).ok


def test_fina_audit_cli_scope_cannot_cross_update(tmp_path, setup, monkeypatch):
    _, p, store, settings = setup
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(DataIngestionService, "_get_research_client", lambda _: p)
    args = ["data", "--storage-root", str(store.root)]
    feed = ["--dataset", "fina_audit", "--end-date", DAY]
    p.pages = [
        pd.DataFrame([dict(ts_code=CODE, ann_date=DAY, end_date="20251231", audit_result="A")])
    ]
    assert cli.main([*args, "init", *feed, "--start-date", DAY]) == 2
    assert cli.main([*args, "init", *feed, "--start-date", DAY, "--source-code", CODE]) == 0
    assert cli.main([*args, "update", *feed, "--source-code", "000002.SZ"]) == 0
    assert len(p.calls) == 1 and p.calls[0][1]["ts_code"] == CODE
