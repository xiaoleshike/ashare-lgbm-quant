"""Offline CLI and raw storage checks for market research observations."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from pydantic import SecretStr

from ashare_quant import cli
from ashare_quant.data.datasets import DEFAULT_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.validation import DataValidator
from test_research_feeds import CODE, DAY
from test_research_feeds import setup as setup

ROWS = {
    "moneyflow_cnt_ths": dict(
        trade_date=DAY,
        ts_code="885001.TI",
        name="T",
        net_buy_amount=1.0,
        net_sell_amount=2.0,
        net_amount=-1.0,
    ),
    "moneyflow_ind_dc": dict(
        trade_date=DAY,
        ts_code="BK1234.DC",
        name="D",
        content_type="行业",
        net_amount=-100000000,
        net_amount_rate=-2,
        rank=1,
    ),
    "limit_step": dict(trade_date=DAY, ts_code=CODE, name="A", nums="3"),
    "sw_daily": dict(
        ts_code="801001.SI",
        trade_date=DAY,
        name="A",
        open=10,
        high=12,
        low=9,
        close=11,
        pct_change=1.0,
    ),
    "margin_coll": dict(
        ts_code=CODE,
        trade_date=DAY,
        seq_no=1,
        pre_qty=10,
        change_qty=-2,
        qty=8,
        guar_mcap=10.0,
        total_mcap=100.0,
        guar_ratio=10.0,
    ),
    "bse_mapping": dict(name="A", o_code="830001.BJ", n_code="920001.BJ", list_date="20210101"),
    "new_share": dict(ts_code=CODE, sub_code="000001", name="A", ipo_date=DAY, issue_date=None),
    "daily_info": dict(
        trade_date=DAY, ts_code="SH_FUND_REITs", ts_name="F", exchange="SH", com_count=2
    ),
    "index_dailybasic": dict(
        trade_date=DAY, ts_code="H30001.CSI", total_mv=32.0, pe=None, pe_ttm=12.0, pb=1.1
    ),
}


def scope(name):
    day = (
        datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d") if name == "bse_mapping" else DAY
    )
    return day, CODE if name == "margin_coll" else None


@pytest.mark.parametrize("name", ROWS)
def test_market_cli_https_replay_and_validator(setup, name, monkeypatch, request):
    if name == "moneyflow_ind_dc":
        request.getfixturevalue("legacy_eastmoney")
    _, _, store, settings = setup
    day, code = scope(name)
    calls = []

    def post(body):
        calls.append((body["api_name"], body["params"]))
        return pd.DataFrame([ROWS[name]])

    settings.tushare_token = SecretStr("test-only")
    monkeypatch.setattr("ashare_quant.data.research_transport._post", post)
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    args = ["data", "--storage-root", str(store.root)]
    feed = ["--dataset", name, "--end-date", day]
    if code:
        feed.extend(["--source-code", code])
    assert name not in DEFAULT_DATASETS
    assert cli.main([*args, "init", *feed, "--start-date", day]) == 0
    spec = get_dataset_spec(name)
    before = store.read_dataset(spec)
    assert len(before) == 1 and before.source_scope.item() == (code or "ALL")
    assert before.source_date.item() == day
    assert cli.main([*args, "update", *feed]) == 0
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)
    assert DataValidator(store).validate_dataset(spec).ok
    params = {"trade_date": day}
    if name == "bse_mapping":
        params = {}
    if name == "new_share":
        params = {"start_date": day, "end_date": day}
        assert before.issue_date.isna().all()
    if code:
        params["ts_code"] = code
    assert calls == [(name, dict(**params, limit=2, offset=0))] * 2


@pytest.mark.parametrize(
    "name,change",
    [
        ("moneyflow_cnt_ths", {"ts_code": "BK1234.DC"}),
        ("moneyflow_cnt_ths", {"net_amount": float("inf")}),
        ("moneyflow_ind_dc", {"content_type": "unknown"}),
        ("moneyflow_ind_dc", {"ts_code": "885001.TI"}),
        ("limit_step", {"nums": "2.5"}),
        ("limit_step", {"nums": "0"}),
        ("sw_daily", {"ts_code": "801001.SH"}),
        ("sw_daily", {"close": 0}),
        ("margin_coll", {"ts_code": "000002.SZ"}),
        ("margin_coll", {"qty": -1}),
        ("bse_mapping", {"n_code": "920001.SZ"}),
        ("bse_mapping", {"n_code": "830001.BJ"}),
        ("new_share", {"ipo_date": "20260126"}),
        ("new_share", {"issue_date": "20250101"}),
        ("new_share", {"ipo_date": "2026-01-27", "issue_date": "20260126"}),
        ("new_share", {"issue_date": "2026123"}),
        ("daily_info", {"exchange": "SZ"}),
        ("index_dailybasic", {"ts_code": "000001.TI"}),
    ],
)
def test_reject_bad_market_evidence(setup, name, change, request):
    if name == "moneyflow_ind_dc":
        request.getfixturevalue("legacy_eastmoney")
    svc, provider, store, _ = setup
    day, code = scope(name)
    provider.pages = [pd.DataFrame([ROWS[name] | change])]
    with pytest.raises(DataValidationError):
        svc.init((name,), day, day, source_code=code)
    assert not store.status(get_dataset_spec(name)).exists


def test_bse_mapping_cannot_backdate_or_merge_codes(setup):
    svc, p, _, _ = setup
    name = "bse_mapping"
    with pytest.raises(DataValidationError, match="today"):
        svc.init((name,), "20010101", "20010101")
    assert not p.calls
    row = ROWS[name]
    p.pages = [pd.DataFrame([row, dict(row, o_code="831111.BJ")]), pd.DataFrame(columns=row)]
    day, _ = scope(name)
    with pytest.raises(DataValidationError, match="duplicate"):
        svc.init((name,), day, day)


def test_mapping_snapshot_must_match_observed_shanghai_date(setup):
    svc, provider, store, _ = setup
    name = "bse_mapping"
    day, _ = scope(name)
    provider.pages = [pd.DataFrame([ROWS[name]])]
    svc.init((name,), day, day)
    spec = get_dataset_spec(name)
    path = next(store.dataset_dir(spec).rglob("*.parquet"))
    frame = pd.read_parquet(path)
    frame["observed_at_utc"] = "2001-01-01T00:00:00+00:00"
    frame.to_parquet(path, index=False)
    assert not DataValidator(store).validate_dataset(spec).ok


def test_ipo_listing_date_can_arrive_after_newer_subscription(setup):
    svc, p, store, _ = setup
    name = "new_share"
    previous = dict(ROWS[name], ipo_date="20260121")
    empty = pd.DataFrame(columns=previous)
    p.pages = [pd.DataFrame([previous]), *[empty] * 5, pd.DataFrame([ROWS[name]])]
    svc.init((name,), "20260121", DAY)
    listed = dict(previous, issue_date="20260128")
    p.pages = [pd.DataFrame([listed]), *[empty] * 5, pd.DataFrame([ROWS[name]]), empty]
    svc.update((name,), "20260128")
    stored = store.read_dataset(get_dataset_spec(name))
    earlier = stored.loc[stored.ipo_date.eq("20260121")]
    assert earlier.source_version.nunique() == 2
    assert earlier.issue_date.isna().sum() == 1
    assert earlier.issue_date.dropna().tolist() == ["20260128"]


def test_collateral_requires_one_scoped_security(setup):
    svc, p, _, _ = setup
    with pytest.raises(DataValidationError):
        svc.init(("margin_coll",), DAY, DAY)
    assert not p.calls
    p.pages = [pd.DataFrame([ROWS["margin_coll"]])]
    svc.init(("margin_coll",), DAY, DAY, source_code=CODE)
    assert svc.update(("margin_coll",), DAY, source_code="000002.SZ")[0].skipped
    assert len(p.calls) == 1


def test_industry_flow_categories_revisions_and_overlap(setup, monkeypatch, legacy_eastmoney):
    svc, p, store, _ = setup
    name = "moneyflow_ind_dc"
    spec = get_dataset_spec(name)
    row = ROWS[name]
    first = pd.DataFrame([row, dict(row, content_type="概念")])
    last = pd.DataFrame([dict(row, content_type="地域")])
    p.pages = [first, last]
    svc.init((name,), DAY, DAY)
    assert [args["offset"] for _, args in p.calls] == [0, 2]
    assert store.status(spec).rows == 3
    p.pages = [first, first.iloc[:1].assign(net_amount=7)]
    with pytest.raises(DataValidationError, match="duplicate"):
        svc.update((name,), DAY)
    p.pages = [first, last.assign(net_amount=8)]
    svc.update((name,), DAY)
    data = store.read_dataset(spec)
    assert data.source_version.nunique() == 2 and len(data) == 6
    legacy_eastmoney()
    monkeypatch.setattr("ashare_quant.data.bounded_scan.BATCH_ROWS", 1)
    assert DataValidator(store).validate_dataset(spec).ok
    path = next(store.dataset_dir(spec).rglob("*.parquet"))
    data.loc[0, "net_amount"] = 77
    data.to_parquet(path, index=False)
    assert not DataValidator(store).validate_dataset(spec).ok
