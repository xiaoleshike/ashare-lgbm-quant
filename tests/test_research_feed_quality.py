"""Row quarantine must preserve the complete response without making it usable."""

import pandas as pd
import pytest

from ashare_quant import cli
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.validation import DataValidator
from test_research_feeds import CODE, DAY
from test_research_feeds import setup as setup
from test_research_feeds_p1 import DAILY, NEXT, OTHER
from test_research_feeds_p2 import ROWS


@pytest.mark.parametrize("name", ["stk_holdernumber", "report_rc"])
def test_quarantine_after_pagination_and_replay(setup, name, monkeypatch):
    svc, p, store, _ = setup
    spec = get_dataset_spec(name)
    if name == "stk_holdernumber":
        row = DAILY[name]
        bad = dict(row, holder_num=None)
        reason = "MISSING_HOLDER_NUM"
    else:
        row = ROWS[name]
        bad = dict(row, ts_code="X26194.SH")
        reason = "INVALID_SECURITY_IDENTITY"
    # An entire first page may be bad; it is not the whole logical response.
    pages = [pd.DataFrame([bad, bad]), pd.DataFrame([row])]
    p.pages = [*pages, *pages, pd.DataFrame([dict(row, ts_code=OTHER)])]
    (result,) = svc.init((name,), DAY, DAY)
    assert result.rows_written == 3 and "quarantined_rows=2" in result.message
    before = store.read_dataset(spec, include_quarantined=True)
    assert len(before) == 3 and set(before.source_rows) == {3}
    assert before.source_quality.value_counts().to_dict() == {reason: 2, "OK": 1}
    if name == "stk_holdernumber":
        assert before.holder_num.isna().sum() == 2
    else:
        assert before.ts_code.tolist().count("X26194.SH") == 2
    usable = store.read_dataset(spec)
    assert usable.ts_code.tolist() == [CODE]
    assert usable.source_quarantined_rows.tolist() == [2]
    with pytest.raises(DataValidationError, match="projection"):
        store.write(spec, usable)
    svc.update((name,), DAY)
    pd.testing.assert_frame_equal(before, store.read_dataset(spec, include_quarantined=True))
    svc.update((name,), DAY)
    assert sorted(store.read_dataset(spec).source_quarantined_rows) == [0, 2]
    monkeypatch.setattr("ashare_quant.data.bounded_scan.BATCH_ROWS", 1)
    validation = DataValidator(store).validate_dataset(spec)
    assert validation.ok and validation.status == "valid_with_quarantine"
    assert reason in validation.warnings[0] and DAY in validation.warnings[0]

    file = next(store.dataset_dir(spec).rglob("*.parquet"))
    raw = pd.read_parquet(file)
    raw.loc[raw.source_quality.eq(reason), "source_quality"] = "OK"
    raw.to_parquet(file, index=False)
    assert not DataValidator(store).validate_dataset(spec).ok
    with pytest.raises(DataValidationError):
        store.read_dataset(spec)


def test_quality_does_not_mask_bad_date_page_or_numeric_error(setup):
    svc, p, store, _ = setup
    row = DAILY["stk_holdernumber"]
    bad = dict(row, holder_num=None)
    for second in [dict(bad, ann_date=NEXT), dict(bad, holder_num=-1), dict(bad, holder_num="x")]:
        p.pages = [pd.DataFrame([row, second]), pd.DataFrame(columns=row)]
        with pytest.raises(DataValidationError):
            svc.init(("stk_holdernumber",), DAY, DAY)
    page = pd.DataFrame([row, bad])
    p.pages = [page, page]
    with pytest.raises(DataValidationError, match="overlap"):
        svc.init(("stk_holdernumber",), DAY, DAY)
    assert not store.status(get_dataset_spec("stk_holdernumber")).exists


@pytest.mark.parametrize("name", ["stk_holdernumber", "report_rc"])
def test_fully_quarantined_date_does_not_seed_or_stop_following_days(setup, name):
    svc, p, store, _ = setup
    spec = get_dataset_spec(name)
    if name == "stk_holdernumber":
        bad = dict(DAILY[name], holder_num=None)
        good = dict(DAILY[name], ann_date=NEXT)
    else:
        bad = dict(ROWS[name], ts_code="X26194.SH")
        good = dict(ROWS[name], report_date=NEXT)
    p.pages = [pd.DataFrame([bad]), pd.DataFrame([bad]), pd.DataFrame([good])]
    svc.init((name,), DAY, DAY)
    assert store.read_dataset(spec).empty
    assert store.max_date(spec) is None
    assert not store.present_dates(spec, DAY, DAY)
    assert svc.update((name,), DAY)[0].skipped and len(p.calls) == 1
    svc.init((name,), DAY, NEXT)
    assert store.observation_dates(spec, "ALL") == (NEXT, NEXT)
    assert store.read_dataset(spec).source_date.tolist() == [NEXT]
    raw = store.read_dataset(spec, include_quarantined=True)
    assert raw.source_date.tolist() == [DAY, NEXT]
    assert raw.source_quarantined_rows.tolist() == [1, 0]
    assert DataValidator(store).validate_dataset(spec).status == "valid_with_quarantine"


def test_calendar_quarantines_closed_day_including_legacy(setup):
    svc, p, store, _ = setup
    spec = get_dataset_spec("bak_basic")
    calendar = get_dataset_spec("trade_cal")
    cal = pd.DataFrame({"exchange": "SSE", "cal_date": [DAY, NEXT], "is_open": [1, 0]})
    store.write(calendar, cal)
    p.pages = [pd.DataFrame([dict(DAILY[spec.name], trade_date=d)]) for d in (DAY, NEXT)]
    (result,) = svc.init((spec.name,), DAY, NEXT)
    assert "quarantined_rows=1" in result.message
    assert store.read_dataset(spec).trade_date.tolist() == [DAY]
    assert store.present_dates(spec, DAY, NEXT) == {DAY}
    assert store.observation_dates(spec, "ALL") == (DAY, DAY)
    raw = store.read_dataset(spec, include_quarantined=True)
    assert raw.source_quality.tolist() == ["OK", "NON_TRADING_DAY"]
    assert DataValidator(store).validate_dataset(spec).status == "valid_with_quarantine"
    # Changing the calendar cannot silently promote a quarantined observation.
    store.write(calendar, cal.assign(is_open=1))
    assert not DataValidator(store).validate_dataset(spec).ok
    store.write(calendar, cal)
    file = next(store.dataset_dir(spec).rglob("*.parquet"))
    pd.read_parquet(file).drop(columns="source_quality").to_parquet(file, index=False)
    original = file.read_bytes()
    assert store.read_dataset(spec).trade_date.tolist() == [DAY]
    assert DataValidator(store).validate_dataset(spec).status == "valid_with_quarantine"
    assert file.read_bytes() == original


@pytest.mark.parametrize("flag", [None, 2, "bad"])
def test_calendar_missing_or_invalid_is_not_closed(setup, flag):
    svc, p, store, _ = setup
    if flag is not None:
        store.write(
            get_dataset_spec("trade_cal"),
            pd.DataFrame([dict(exchange="SSE", cal_date=DAY, is_open=flag)]),
        )
    with pytest.raises(DataValidationError, match="trade_cal"):
        svc.init(("bak_basic",), DAY, DAY)
    assert not p.calls


def test_incomplete_calendar_stops_before_the_first_query(setup):
    svc, p, store, _ = setup
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame(
            [
                dict(exchange="SSE", cal_date=DAY, is_open=1),
                dict(exchange="SZSE", cal_date=NEXT, is_open=1),
            ]
        ),
    )
    with pytest.raises(DataValidationError, match="trade_cal"):
        svc.init(("bak_basic",), DAY, NEXT)
    assert not p.calls


def test_legacy_and_quarantined_versions_keep_complete_identity(setup):
    svc, p, store, _ = setup
    spec = get_dataset_spec("stk_holdernumber")
    row = DAILY[spec.name]
    p.pages = [
        pd.DataFrame([row]),
        pd.DataFrame([row, dict(row, holder_num=None)]),
        pd.DataFrame(columns=row),
    ]
    svc.init((spec.name,), DAY, DAY)
    file = next(store.dataset_dir(spec).rglob("*.parquet"))
    legacy = pd.read_parquet(file).drop(columns="source_quality")
    legacy.to_parquet(file, index=False)
    svc.update((spec.name,), DAY)
    raw = store.read_dataset(spec, include_quarantined=True)
    assert len(raw) == 3 and raw.source_version.nunique() == 2
    assert (
        raw.loc[raw.source_version.eq(legacy.source_version.item()), "observed_at_utc"].item()
        == legacy.observed_at_utc.item()
    )
    assert sorted(store.read_dataset(spec).source_quarantined_rows) == [0, 1]
    assert DataValidator(store).validate_dataset(spec).status == "valid_with_quarantine"
    rows = pd.read_parquet(file)
    rows.loc[rows.holder_num.notna()].to_parquet(file, index=False)
    assert not DataValidator(store).validate_dataset(spec).ok


def test_cli_reports_partial_dates_and_validates_raw_payload(setup, monkeypatch, capsys):
    _, p, store, settings = setup
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(DataIngestionService, "_get_research_client", lambda _: p)
    spec = get_dataset_spec("report_rc")
    row = ROWS[spec.name]
    p.pages = [
        pd.DataFrame([row, dict(row, ts_code="X26194.SH")]),
        pd.DataFrame(columns=row),
        pd.DataFrame([dict(row, report_date=NEXT)]),
    ]
    args = ["data", "--storage-root", str(store.root)]
    ds = ["--dataset", spec.name]
    assert cli.main([*args, "init", *ds, "--start-date", DAY, "--end-date", NEXT]) == 0
    output = capsys.readouterr().out
    assert "quarantined_rows=1" in output and DAY in output
    assert store.read_dataset(spec).source_date.tolist() == [DAY, NEXT]
    assert cli.main([*args, "validate", *ds]) == 0
    assert "valid_with_quarantine" in capsys.readouterr().out
    file = next(store.dataset_dir(spec).rglob("*.parquet"))
    raw = pd.read_parquet(file)
    raw.loc[raw.ts_code.eq("X26194.SH"), "report_title"] = "altered"
    raw.to_parquet(file, index=False)
    assert cli.main([*args, "validate", *ds]) == 1
