"""P2 request boundaries, versioned Parquet observations and replay."""

import pandas as pd
import pytest

from ashare_quant.config import AppSettings
from ashare_quant.data.datasets import DEFAULT_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.validation import DataValidator
from test_research_feeds import CODE, DAY
from test_research_feeds import setup as setup

PERIOD = "20251231"
FUND = "001753.OF"
SCOPED = {"top10_floatholders": CODE, "fund_portfolio": FUND}
DAILY = {
    "stk_shock": "trade_date",
    "stk_high_shock": "trade_date",
    "stk_seasoned": "ann_date",
    "block_trade": "trade_date",
    "report_rc": "report_date",
}
SHOCK = dict(ts_code=CODE, trade_date=DAY, reason="A", period="2026-01-23-2026-01-27")
DATES = dict(end_date=PERIOD, ann_date=DAY)
ROWS = {
    "stk_shock": SHOCK,
    "stk_high_shock": dict(SHOCK, trade_date="2026-01-27"),
    "stk_seasoned": dict(
        ts_code=CODE, ann_date=DAY, first_ann_date="20251031", cur_stage="plan", update_flag="0"
    ),
    "block_trade": dict(
        ts_code="600000.SH", trade_date=DAY, price=12.5, vol=2.0, amount=25.0, buyer="A", seller="B"
    ),
    "report_rc": dict(
        ts_code=CODE,
        report_date=DAY,
        quarter="2027Q4",
        org_name="A",
        report_title="B",
        create_time="2026-01-28 09:15:00",
    ),
    "top10_floatholders": dict(
        DATES, ts_code=CODE, holder_name="A", hold_amount=100, hold_ratio=1.2, hold_float_ratio=2.5
    ),
    "fund_portfolio": dict(DATES, ts_code=FUND, symbol="920001.BJ", mkv=1200.0, amount=100.0),
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setattr("test_research_feeds.load_settings", lambda _: AppSettings())


@pytest.mark.parametrize(
    "name,field,value",
    [
        ("stk_shock", "reason", "B"),
        ("stk_high_shock", "reason", "C"),
        ("stk_seasoned", "update_flag", "1"),
        ("block_trade", "buyer", "C"),
        ("report_rc", "create_time", "2026-01-28 09:16:00"),
        ("top10_floatholders", "hold_float_ratio", 2.6),
        ("fund_portfolio", "mkv", 1250.0),
    ],
)
def test_query_replay_and_revision(setup, name, field, value):
    svc, p, store, _ = setup
    spec = get_dataset_spec(name)
    assert name not in DEFAULT_DATASETS
    code = SCOPED.get(name)
    day = PERIOD if code else DAY
    expected = dict(ts_code=code, period=day) if code else {DAILY[name]: day}
    row = ROWS[name]
    original = pd.DataFrame([row])
    p.pages = [original, original, original.assign(**{field: value})]
    assert svc.init((name,), day, day, source_code=code)[0].rows_written == 1
    before = store.read_dataset(spec)
    assert before[list(row)].to_dict("records") == [row]
    assert before.source_date.item() == day
    assert before.source_scope.item() == (code or "ALL")
    svc.update((name,), day, source_code=code)
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)
    svc.update((name,), day, source_code=code)
    after = store.read_dataset(spec)
    assert after.source_version.nunique() == 2
    assert sorted(after[field]) == sorted([row[field], value])
    assert DataValidator(store).validate_dataset(spec).ok
    assert len(p.calls) == 3
    for endpoint, params in p.calls:
        assert endpoint == name
        filters = {k: v for k, v in params.items() if k not in ("limit", "offset", "fields")}
        assert filters == expected
        if name == "report_rc":
            assert "create_time" in params["fields"].split(",")


@pytest.mark.parametrize("name", DAILY)
def test_calendar_days_include_empty_weekend(setup, name):
    svc, p, store, _ = setup
    frame = pd.DataFrame([ROWS[name]])
    p.pages = [frame.iloc[:0], frame.iloc[:0], frame]
    assert svc.init((name,), "20260125", DAY)[0].rows_written == 1
    assert [q[DAILY[name]] for _, q in p.calls] == ["20260125", "20260126", DAY]
    assert store.read_dataset(get_dataset_spec(name)).source_date.tolist() == [DAY]


@pytest.mark.parametrize("name", ROWS)
def test_reject_invalid_scope_before_request(setup, name):
    svc, p, _, _ = setup
    day = PERIOD if name in SCOPED else DAY
    invalid = [None, "12345.SH", "000001.HK", f"{CODE},600000.SH"] if name in SCOPED else [CODE]
    if name == "top10_floatholders":
        invalid.append(FUND)
    for code in invalid:
        with pytest.raises(DataValidationError):
            svc.init((name,), day, day, source_code=code)
        with pytest.raises(DataValidationError):
            svc.update((name,), day, source_code=code)
    assert not p.calls


@pytest.mark.parametrize("name", SCOPED)
def test_exact_quarter_and_empty_next_period(setup, name):
    svc, p, store, _ = setup
    code = "510300.SH" if name == "fund_portfolio" else "920001.BJ"
    spec = get_dataset_spec(name)
    for end in ("20251230", PERIOD):
        with pytest.raises(DataValidationError):
            svc.init((name,), "20251230", end, source_code=code)
    for end in (None, "20260330"):
        with pytest.raises(DataValidationError):
            svc.update((name,), end, source_code=code)
    assert not p.calls
    frame = pd.DataFrame([ROWS[name]]).assign(ts_code=code)
    p.pages = [frame, frame.iloc[:0]]
    assert svc.init((name,), PERIOD, PERIOD, source_code=code)[0].rows_written == 1
    before = store.read_dataset(spec)
    assert svc.update((name,), "20260331", source_code=code)[0].rows_written == 0
    assert [q["period"] for _, q in p.calls] == [PERIOD, "20260331"]
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)


@pytest.mark.parametrize("name,field", [(n, k) for n, row in ROWS.items() for k in row])
def test_missing_required_column(setup, name, field):
    svc, p, store, _ = setup
    day = PERIOD if name in SCOPED else DAY
    p.pages = [pd.DataFrame([ROWS[name]]).drop(columns=field)]
    with pytest.raises(DataValidationError):
        svc.init((name,), day, day, source_code=SCOPED.get(name))
    assert not store.status(get_dataset_spec(name)).exists


@pytest.mark.parametrize(
    "name,field,bad",
    [(n, DAILY.get(n, "end_date"), "20250930") for n in ROWS]
    + [(n, "ts_code", "600001.SH" if n in SCOPED else FUND) for n in ROWS]
    + [("fund_portfolio", "symbol", value) for value in (FUND, "12345.SH")],
)
def test_wrong_response_identity_cannot_replace_seed(setup, name, field, bad):
    svc, p, store, _ = setup
    code = SCOPED.get(name)
    day = PERIOD if code else DAY
    frame = pd.DataFrame([ROWS[name]])
    p.pages = [frame, frame.assign(**{field: bad})]
    assert svc.init((name,), day, day, source_code=code)[0].rows_written == 1
    spec = get_dataset_spec(name)
    before = store.read_dataset(spec)
    with pytest.raises(DataValidationError):
        svc.update((name,), day, source_code=code)
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)


def test_identical_block_trades_are_not_one_trade(setup):
    svc, p, store, _ = setup
    name = "block_trade"
    pair = pd.DataFrame([ROWS[name]] * 2)
    p.pages = [pair, pair.iloc[:0], pair, pair.iloc[:0], pair.iloc[:1]]
    assert svc.init((name,), DAY, DAY)[0].rows_written == 2
    spec = get_dataset_spec(name)
    before = store.read_dataset(spec)
    assert sorted(before.source_ordinal) == [0, 1]
    svc.update((name,), DAY)
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)
    svc.update((name,), DAY)
    assert sorted(store.read_dataset(spec).groupby("source_version").size()) == [1, 2]
    assert DataValidator(store).validate_dataset(spec).ok
