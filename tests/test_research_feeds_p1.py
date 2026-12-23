"""P1 observation contracts through the service and isolated Parquet store."""

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from ashare_quant.config import AppSettings
from ashare_quant.data.datasets import DEFAULT_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError, TusharePermissionError
from ashare_quant.data.validation import DataValidator
from test_research_feeds import CODE, DAY
from test_research_feeds import setup as setup

INDEX = "000300.SH"
OTHER = "600000.SH"
NEXT = "20260128"
SCOPED = {"fina_audit": CODE, "index_member_all": CODE, "index_weight": INDEX}
SNAPSHOTS = ("index_classify", "index_member_all")
DAILY = {
    "fina_audit": dict(ts_code=CODE, ann_date=DAY, end_date="20251231", audit_result="A"),
    "bak_basic": dict(trade_date=DAY, ts_code=CODE, name="A", list_date="19910403"),
    "stk_alert": dict(ts_code=CODE, start_date=DAY, end_date="20260205", type="alert"),
    "stk_holdernumber": dict(ts_code=CODE, ann_date=DAY, end_date="20251231", holder_num=50),
}
P1 = (*DAILY, *SNAPSHOTS, "index_weight")


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    # Keep the shared fixture's fake client and tmp_path; bypass local config and secrets.
    monkeypatch.setattr("test_research_feeds.load_settings", lambda _: AppSettings())


def _local_calendar(store):
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame({"exchange": "SSE", "cal_date": [DAY, NEXT], "is_open": 1}),
    )


def _day(name):
    if name in SNAPSHOTS:
        return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    return DAY


def _batch(store, name, day, rows):
    spec = get_dataset_spec(name)
    frame = store.read_dataset(spec, day, day)
    assert len(frame) == rows
    assert set(frame.source_date) == {day}
    assert set(frame.source_scope) == {SCOPED.get(name, "ALL")}
    assert frame.source_version.nunique() == 1
    assert sorted(frame.source_ordinal) == list(range(rows))
    assert set(frame.source_rows) == {rows}
    assert frame.observed_at_utc.str.endswith("+00:00").all()
    assert frame.source_query.nunique() == 1
    assert json.loads(frame.source_query.iloc[0])["endpoint"] == name
    assert DataValidator(store).validate_dataset(spec).ok
    return frame


@pytest.mark.parametrize("name", P1)
def test_scope_cold_update_and_permission(setup, name):
    svc, p, store, _ = setup
    if name == "bak_basic":
        _local_calendar(store)
    day = _day(name)
    assert name not in DEFAULT_DATASETS
    bad = None if name in SCOPED else CODE
    with pytest.raises(DataValidationError):
        svc.init((name,), day, day, source_code=bad)
    with pytest.raises(DataValidationError):
        svc.update((name,), day, source_code=bad)
    code = SCOPED.get(name)
    assert svc.update((name,), day, source_code=code)[0].skipped
    assert not p.calls
    p.pages = [TusharePermissionError("denied")]
    result = svc.init((name,), day, day, source_code=code)[0]
    assert result.skipped and result.rows_written == 0
    assert len(p.calls) == 1 and p.calls[0][0] == name
    assert not store.status(get_dataset_spec(name)).exists


@pytest.mark.parametrize("name", SCOPED)
def test_scope_must_be_one_dataset_and_one_code(setup, name):
    svc, p, _, _ = setup
    day = _day(name)
    with pytest.raises(DataValidationError):
        svc.init((name,), day, day, source_code=f"{SCOPED[name]},{OTHER}")
    with pytest.raises(DataValidationError):
        svc.init((name, "bak_basic"), day, day, source_code=SCOPED[name])
    assert not p.calls


@pytest.mark.parametrize(
    "name,request_date,response_date",
    [
        ("fina_audit", "range", "ann_date"),
        ("bak_basic", "trade_date", "trade_date"),
        ("stk_alert", "trade_date", "start_date"),
        ("stk_holdernumber", "ann_date", "ann_date"),
    ],
)
def test_daily_filters_and_rejected_update(setup, name, request_date, response_date):
    svc, p, store, _ = setup
    if name == "bak_basic":
        _local_calendar(store)
    code = SCOPED.get(name)
    row = DAILY[name]
    p.pages = [pd.DataFrame([dict(row, **{response_date: day})]) for day in (DAY, NEXT)]
    result = svc.init((name,), DAY, NEXT, source_code=code)[0]
    assert result.rows_written == 2 and not result.skipped
    assert [endpoint for endpoint, _ in p.calls] == [name, name]
    for day, (_, params) in zip((DAY, NEXT), p.calls, strict=True):
        expected = (
            dict(ts_code=CODE, start_date=day, end_date=day)
            if request_date == "range"
            else {request_date: day}
        )
        filters = {k: v for k, v in params.items() if k not in ("offset", "limit", "fields")}
        assert filters == expected
        frame = _batch(store, name, day, 1)
        assert frame.iloc[0][list(row)].to_dict() == dict(row, **{response_date: day})

    spec = get_dataset_spec(name)
    before = store.read_dataset(spec)
    p.pages = [pd.DataFrame([dict(row, **{response_date: NEXT})])]
    with pytest.raises(DataValidationError):
        svc.update((name,), DAY, source_code=code)
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)


@pytest.mark.parametrize(
    "name,field",
    [
        ("fina_audit", "audit_result"),
        ("bak_basic", "list_date"),
        ("bak_basic", "name"),
        ("stk_alert", "end_date"),
        ("stk_alert", "type"),
        ("stk_holdernumber", "end_date"),
        ("stk_holdernumber", "holder_num"),
    ],
)
def test_daily_missing_column(setup, name, field):
    svc, p, store, _ = setup
    if name == "bak_basic":
        _local_calendar(store)
    p.pages = [pd.DataFrame([DAILY[name]]).drop(columns=field)]
    with pytest.raises(DataValidationError):
        svc.init((name,), DAY, DAY, source_code=SCOPED.get(name))
    assert not store.status(get_dataset_spec(name)).exists


def test_audit_code_isolation_and_correction(setup):
    svc, p, store, _ = setup
    name = "fina_audit"
    spec = get_dataset_spec(name)
    original = pd.DataFrame([DAILY[name]])
    p.pages = [original]
    svc.init((name,), DAY, DAY, source_code=CODE)
    before = _batch(store, name, DAY, 1)
    assert svc.update((name,), DAY, source_code=OTHER)[0].skipped
    assert len(p.calls) == 1
    p.pages = [original.assign(ts_code=OTHER), original, original.assign(audit_result="B")]
    with pytest.raises(DataValidationError):
        svc.update((name,), DAY, source_code=CODE)
    svc.update((name,), DAY, source_code=CODE)
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)
    svc.update((name,), DAY, source_code=CODE)
    after = store.read_dataset(spec)
    assert after.source_version.nunique() == 2
    assert sorted(after.audit_result) == ["A", "B"]
    assert set(after.end_date) == {"20251231"}


@pytest.mark.parametrize("count", [0, -1, 2.5, "invalid"])
def test_holder_count_must_be_positive_integer(setup, count):
    svc, p, store, _ = setup
    name = "stk_holdernumber"
    p.pages = [pd.DataFrame([dict(DAILY[name], holder_num=count)])]
    with pytest.raises(DataValidationError):
        svc.init((name,), DAY, DAY)
    assert not store.status(get_dataset_spec(name)).exists


def test_permission_failure_does_not_publish_partial_page_set(setup):
    svc, p, store, _ = setup
    _local_calendar(store)
    name = "bak_basic"
    row = DAILY[name]
    full = pd.DataFrame([row, dict(row, ts_code=OTHER)]).assign(trade_date=NEXT)
    p.pages = [pd.DataFrame([row]), full, TusharePermissionError("denied")]
    result = svc.init((name,), DAY, NEXT)[0]
    assert result.skipped and result.rows_written == 1
    assert [(q["trade_date"], q["offset"]) for _, q in p.calls] == [(DAY, 0), (NEXT, 0), (NEXT, 2)]
    assert store.status(get_dataset_spec(name)).max_date == DAY
    p.pages = [pd.DataFrame([row]), full, full.iloc[:0]]
    assert not svc.update((name,), NEXT)[0].skipped
    assert store.status(get_dataset_spec(name)).rows == 3
    assert set(_batch(store, name, NEXT, 2).ts_code) == {CODE, OTHER}


@pytest.mark.parametrize("name", SNAPSHOTS)
def test_snapshot_rejects_other_dates_and_ranges(setup, name):
    svc, p, _, _ = setup
    today = _day(name)
    tomorrow = (datetime.strptime(today, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")
    for start in (today, tomorrow):
        with pytest.raises(DataValidationError):
            svc.init((name,), start, tomorrow, source_code=SCOPED.get(name))
    assert not p.calls


def _dictionary():
    # Different parent codes make a cross-version join observable.
    pages = []
    for src, prefix in (("SW2014", "11"), ("SW2021", "12")):
        parent = "0"
        for level, suffix, index in (
            ("L1", "0000", "801010.SI"),
            ("L2", "0100", "801016.SI"),
            ("L3", "0101", "850111.SI"),
        ):
            row = dict(
                src=src,
                level=level,
                index_code=index,
                industry_name=f"{src}-{level}",
                industry_code=prefix + suffix,
                parent_code=parent,
            )
            pages.append(pd.DataFrame([row]))
            parent = row["industry_code"]
    return pages


def test_classify_six_queries_one_snapshot_and_late_failure(setup):
    svc, p, store, _ = setup
    name = "index_classify"
    today = _day(name)
    p.pages = _dictionary()
    assert svc.init((name,), today, today)[0].rows_written == 6
    expected = [(s, level) for s in ("SW2014", "SW2021") for level in ("L1", "L2", "L3")]
    assert [(q["src"], q["level"]) for _, q in p.calls] == expected
    assert all(endpoint == name and "src" in q["fields"].split(",") for endpoint, q in p.calls)
    before = _batch(store, name, today, 6)
    assert sorted(zip(before.src, before.level, strict=True)) == expected
    assert len(json.loads(before.source_query.iloc[0])["params"]) == 6
    p.pages = _dictionary()
    p.pages[0] = p.pages[0].assign(industry_name="changed")
    p.pages[-1] = TusharePermissionError("denied")
    result = svc.update((name,), today)[0]
    assert result.skipped and result.rows_written == 0
    pd.testing.assert_frame_equal(store.read_dataset(get_dataset_spec(name)), before)


@pytest.mark.parametrize("fault", ["src", "level", "missing", "empty", "cross_version", "depth"])
def test_classify_rejects_inconsistent_dictionary(setup, fault):
    svc, p, store, _ = setup
    name = "index_classify"
    today = _day(name)
    p.pages = _dictionary()
    last = p.pages[-1]
    p.pages[-1] = {
        "src": last.assign(src="SW2014"),
        "level": last.assign(level="L2"),
        "missing": last.drop(columns="industry_name"),
        "empty": last.iloc[:0],
        "cross_version": last.assign(parent_code="110100"),
        "depth": last.assign(parent_code="120000"),
    }[fault]
    with pytest.raises(DataValidationError):
        svc.init((name,), today, today)
    assert not store.status(get_dataset_spec(name)).exists


def _members():
    current = pd.DataFrame(
        [
            dict(
                ts_code=CODE,
                l1_code="801010.SI",
                l2_code="801016.SI",
                l3_code="850111.SI",
                in_date="20220104",
                out_date=None,
                is_new="Y",
            )
        ]
    )
    past = current.assign(is_new="N", in_date="20180102", out_date="20211231")
    return current, past


def test_member_empty_history_then_new_snapshot(setup):
    svc, p, store, _ = setup
    name = "index_member_all"
    today = _day(name)
    current, past = _members()
    p.pages = [current, past.iloc[:0], current, past]
    svc.init((name,), today, today, source_code=CODE)
    first = _batch(store, name, today, 1)
    assert first.is_new.tolist() == ["Y"]
    assert first.out_date.isna().all()
    assert not svc.update((name,), today, source_code=CODE)[0].skipped
    assert [(q["ts_code"], q["is_new"]) for _, q in p.calls] == [(CODE, "Y"), (CODE, "N")] * 2
    after = store.read_dataset(get_dataset_spec(name))
    assert after.groupby("source_version").size().sort_values().tolist() == [1, 2]
    assert sorted(after.is_new) == ["N", "Y", "Y"]
    assert after.loc[after.is_new == "N", "out_date"].item() == "20211231"


@pytest.mark.parametrize("fault", ["bare_empty", "code", "group", "interval", "column"])
def test_bad_history_does_not_publish_current_members(setup, fault):
    svc, p, store, _ = setup
    name = "index_member_all"
    today = _day(name)
    current, past = _members()
    invalid = {
        "bare_empty": pd.DataFrame(),
        "code": past.assign(ts_code=OTHER),
        "group": current,
        "interval": past.assign(out_date="20170101"),
        "column": past.drop(columns="l3_code"),
    }[fault]
    p.pages = [current, invalid]
    with pytest.raises(DataValidationError):
        svc.init((name,), today, today, source_code=CODE)
    assert not store.status(get_dataset_spec(name)).exists


def _weights():
    return pd.DataFrame(
        {
            "index_code": INDEX,
            "con_code": [f"{600000 + i}.SH" for i in range(300)],
            "trade_date": DAY,
            "weight": [0.25] * 200 + [0.5] * 100,
        }
    )


def test_weight_days_are_independent_even_with_an_empty_day(setup):
    svc, p, store, settings = setup
    settings.data.tushare_page_size = 400
    name = "index_weight"
    frame = _weights()
    p.pages = [frame.iloc[:0], frame.assign(trade_date=NEXT)]
    assert svc.init((name,), DAY, NEXT, source_code=INDEX)[0].rows_written == 300
    assert [(q["index_code"], q["start_date"], q["end_date"]) for _, q in p.calls] == [
        (INDEX, DAY, DAY),
        (INDEX, NEXT, NEXT),
    ]
    assert store.status(get_dataset_spec(name)).min_date == NEXT
    assert set(_batch(store, name, NEXT, 300).trade_date) == {NEXT}


@pytest.mark.parametrize("total", [99, 100, 101])
def test_index_weight_complete_across_pages_and_replay(setup, total):
    svc, p, store, settings = setup
    settings.data.tushare_page_size = 200
    name = "index_weight"
    frame = _weights()
    frame.loc[296:, "weight"] += (total - 100) / 4
    p.pages = [frame.iloc[:200], frame.iloc[200:]]
    assert svc.init((name,), DAY, DAY, source_code=INDEX)[0].rows_written == 300
    before = _batch(store, name, DAY, 300)
    assert before.weight.sum() == total
    assert set(before.con_code) == set(frame.con_code)
    assert [q["offset"] for _, q in p.calls] == [0, 200]
    assert all(
        endpoint == name and q["index_code"] == INDEX and q["start_date"] == q["end_date"] == DAY
        for endpoint, q in p.calls
    )
    # Page boundaries and order are not part of a logical version.
    settings.data.tushare_page_size = 400
    p.pages = [frame.iloc[::-1]]
    svc.update((name,), DAY, source_code=INDEX)
    assert len(p.calls) == 3 and p.calls[-1][1]["index_code"] == INDEX
    pd.testing.assert_frame_equal(store.read_dataset(get_dataset_spec(name)), before)


@pytest.mark.parametrize(
    "fault", ["index", "date", "duplicate", "zero", "negative", "null", "low", "high", "299", "301"]
)
def test_index_weight_rejects_invalid_composition(setup, fault):
    svc, p, store, settings = setup
    settings.data.tushare_page_size = 200
    name = "index_weight"
    frame = _weights()
    if fault == "index":
        frame.loc[299, "index_code"] = "000905.SH"
    elif fault == "date":
        frame.loc[299, "trade_date"] = NEXT
    elif fault == "duplicate":
        # Same constituent across pages with distinct weights, not a repeated provider row.
        frame.loc[299, "con_code"] = frame.loc[0, "con_code"]
    elif fault == "299":
        frame = frame.iloc[:-1]
    elif fault == "301":
        frame = pd.concat([frame, frame.tail(1).assign(con_code="600300.SH")])
    elif fault == "low":
        frame.loc[295:, "weight"] = 0.25
    else:
        frame.loc[299, "weight"] = {"zero": 0.0, "negative": -0.25, "null": None, "high": 1.75}[
            fault
        ]
    p.pages = [frame.iloc[:200], frame.iloc[200:]]
    with pytest.raises(DataValidationError):
        svc.init((name,), DAY, DAY, source_code=INDEX)
    assert len(p.calls) == 2
    assert not store.status(get_dataset_spec(name)).exists
