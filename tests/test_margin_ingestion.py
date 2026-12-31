from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest

from ashare_quant.cli import build_parser, selected_datasets
from ashare_quant.config import load_settings
from ashare_quant.data.datasets import DEFAULT_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import (
    DataValidationError,
    TushareNoDataError,
    TushareRequestError,
)
from ashare_quant.data.ingestion import DataIngestionService, DownloadResult, iter_year_chunks
from ashare_quant.data.storage import ParquetDataStore


class Provider:
    def __init__(self, respond: Callable[[str, dict], pd.DataFrame]) -> None:
        self.respond = respond
        self.calls: list[tuple[str, dict]] = []

    def query(self, endpoint: str, **params: object) -> pd.DataFrame:
        self.calls.append((endpoint, params))
        if endpoint == "trade_cal":
            days = pd.date_range(params["start_date"], params["end_date"])
            return pd.DataFrame(
                {
                    "cal_date": days.strftime("%Y%m%d"),
                    "exchange": "SSE",
                    "is_open": days.weekday < 5,
                }
            )
        return self.respond(endpoint, params)


def ingestion(tmp_path, respond):
    provider = Provider(respond)
    store = ParquetDataStore(tmp_path)
    service = DataIngestionService(load_settings("config/default.yaml"), store, provider)
    return service, provider, store


def test_calendar_dependency_chunks_from_leap_day_are_contiguous():
    assert list(iter_year_chunks("20240229", "20250301", 1)) == [
        ("20240229", "20250227"),
        ("20250228", "20250301"),
    ]


def test_margin_month_publication_resume_and_revision(tmp_path):
    spec = get_dataset_spec("margin_mkt_m")
    assert spec.optional and spec.name not in DEFAULT_DATASETS
    releases = {"202312": 12.0, "202401": 1.0}

    def respond(endpoint, params):
        assert endpoint == spec.endpoint
        month = params["month"]
        if month not in releases:
            raise TushareNoDataError("not yet published")
        return pd.DataFrame({"month": [month], "rzrqye": [releases[month]]})

    service, provider, store = ingestion(tmp_path, respond)
    service.init((spec.name,), "20231231", "20240229")
    assert provider.calls == [(spec.name, {"month": m}) for m in ("202312", "202401", "202402")]
    assert store.status(spec).max_date == "202401"
    assert store.read_dataset(spec, "20240131", "20240201").month.tolist() == ["202401"]
    releases.update({"202401": 1.5, "202402": 2.0})
    provider.calls.clear()
    service.update((spec.name,), "20240301")
    assert provider.calls == [
        (spec.name, {"month": m}) for m in ("202312", "202401", "202402", "202403")
    ]
    assert store.read_dataset(spec).set_index("month").rzrqye.to_dict() == releases
    assert not (store.dataset_dir(spec) / "_empty").exists()


def test_margin_daily_bounded_partial_months_sparse_and_revised(tmp_path):
    spec = get_dataset_spec("margin_mkt_d")
    assert spec.optional and spec.name not in DEFAULT_DATASETS
    releases = {"20240229": 1.0}

    def respond(endpoint, params):
        assert endpoint == spec.endpoint
        return pd.DataFrame(
            [
                {"trade_date": date, "total_balance": value}
                for date, value in releases.items()
                if params["start_date"] <= date <= params["end_date"]
            ]
        )

    service, provider, store = ingestion(tmp_path, respond)
    service.init((spec.name,), "20240228", "20240305")
    assert provider.calls == [
        (spec.name, {"start_date": "20240228", "end_date": "20240229"}),
        (spec.name, {"start_date": "20240301", "end_date": "20240305"}),
    ]
    assert store.max_date(spec) == "20240229"
    releases.update({"20240229": 2.0, "20240304": 3.0})
    service.update((spec.name,), "20240305")
    assert store.read_dataset(spec).set_index("trade_date").total_balance.to_dict() == releases
    assert service.scan_gaps((spec.name,), "20240228", "20240305")[0].skipped
    assert not (store.dataset_dir(spec) / "_empty").exists()


def eligibility(day, exchange, codes=None):
    if codes is None:
        codes = ["000001." + {"SSE": "SH", "SZSE": "SZ", "BSE": "BJ"}[exchange]]
    return pd.DataFrame(
        {"trade_date": day, "exchange": exchange, "ts_code": list(codes), "name": "original"}
    )


def test_margin_eligibility_exchange_identity_and_lagged_update(tmp_path):
    spec = get_dataset_spec("margin_secs")
    assert spec.optional and spec.name not in DEFAULT_DATASETS
    revised = False

    def respond(endpoint, params):
        assert endpoint == spec.endpoint
        exchange = params["exchange"]
        if exchange == "BSE" and params["trade_date"] == "20240304" and not revised:
            raise TushareNoDataError("not published")
        frame = eligibility(params["trade_date"], exchange)
        return frame.assign(name="revision") if revised else frame

    service, provider, store = ingestion(tmp_path, respond)
    with pytest.raises(DataValidationError, match="incomplete exchanges.*BSE"):
        service.init((spec.name,), "20240301", "20240304")
    expected = [
        (spec.name, {"trade_date": day, "exchange": exchange})
        for day in ("20240301", "20240304")
        for exchange in ("SSE", "SZSE", "BSE")
    ]
    assert provider.calls[1:] == expected
    assert store.status(spec).rows == 3
    revised = True
    provider.calls.clear()
    service.update((spec.name,), "20240304")
    assert provider.calls == expected
    frame = store.read_dataset(spec)
    assert len(frame) == 6 and not frame.duplicated(list(spec.primary_key)).any()
    assert set(frame.exchange) == {"SSE", "SZSE", "BSE"}
    assert set(frame.ts_code) == {"000001.SH", "000001.SZ", "000001.BJ"}
    assert frame.name.eq("revision").all()
    assert not (store.dataset_dir(spec) / "_empty").exists()


@pytest.mark.parametrize(
    ("dataset", "response", "error"),
    [
        ("margin_mkt_m", pd.DataFrame({"month": ["202401"], "rzrqye": [1]}), "dates"),
        ("margin_mkt_m", pd.DataFrame({"month": ["20240229"], "rzrqye": [1]}), "dates"),
        ("margin_mkt_m", pd.DataFrame({"month": ["202402"] * 2, "rzrqye": [1, 2]}), "duplicate"),
        ("margin_mkt_d", pd.DataFrame({"trade_date": ["20240301"], "total_balance": [1]}), "dates"),
        ("margin_mkt_d", pd.DataFrame({"trade_date": ["20240229"] * 4000}), "row limit"),
        ("margin_secs", eligibility("20240229", "BSE"), "unexpected exchange"),
        ("margin_secs", eligibility("20240228", "SSE"), "dates"),
        ("margin_secs", eligibility("20240229", "SSE", ["000001"] * 6000), "row limit"),
        ("margin_secs", eligibility("20240229", "SSE", [None]), "security code"),
        ("margin_secs", eligibility("20240229", "SSE", ["000001.SH "]), "security code"),
        ("margin_secs", eligibility("20240229", "SSE", ["000001.BJ"]), "security code"),
        ("margin_secs", eligibility("20240229", "SSE").drop(columns="exchange"), "required"),
    ],
)
def test_margin_rejects_untrusted_slice_before_write(tmp_path, dataset, response, error):
    service, _, store = ingestion(tmp_path, lambda endpoint, params: response)
    with pytest.raises(DataValidationError, match=error):
        service.init((dataset,), "20240229", "20240229")
    assert not store.status(get_dataset_spec(dataset)).exists


def test_margin_eligibility_failed_exchange_does_not_commit_partial_day(tmp_path):
    def respond(endpoint, params):
        if params["exchange"] == "BSE" and params["trade_date"] == "20240305":
            raise TushareRequestError("timeout")
        return eligibility(params["trade_date"], params["exchange"])

    service, _, store = ingestion(tmp_path, respond)
    with pytest.raises(TushareRequestError, match="timeout"):
        service.init(("margin_secs",), "20240304", "20240305")
    status = store.status(get_dataset_spec("margin_secs"))
    assert (status.max_date, status.rows) == ("20240304", 3)


def test_margin_eligibility_uses_bse_business_inception(tmp_path):
    service, provider, store = ingestion(
        tmp_path, lambda _, p: eligibility(p["trade_date"], p["exchange"])
    )
    service.init(("margin_secs",), "20230210", "20230213")
    exchanges = [
        (p["trade_date"], p["exchange"]) for name, p in provider.calls if name == "margin_secs"
    ]
    assert exchanges == [
        ("20230210", "SSE"),
        ("20230210", "SZSE"),
        ("20230213", "SSE"),
        ("20230213", "SZSE"),
        ("20230213", "BSE"),
    ]
    assert store.status(get_dataset_spec("margin_secs")).rows == 5


def test_margin_eligibility_removal_or_partial_replay_preserves_original_day(tmp_path):
    revised = False

    def respond(_, p):
        rows = eligibility(p["trade_date"], p["exchange"])
        if p["exchange"] == "SSE" and not revised:
            rows = pd.concat([rows, rows.assign(ts_code="600000.SH")])
        return rows.assign(name="new" if revised else "old")

    spec = get_dataset_spec("margin_secs")
    service, _, store = ingestion(tmp_path, respond)
    service.init((spec.name,), "20240301", "20240301")
    before = store.read_dataset(spec)
    revised = True
    with pytest.raises(DataValidationError, match="refetch omits 1 prior membership keys"):
        service.update((spec.name,), "20240301")
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)


def test_margin_no_exchanges_published_no_marker_or_membership(tmp_path):
    spec = get_dataset_spec("margin_secs")
    service, _, store = ingestion(tmp_path, lambda _, p: pd.DataFrame())
    service.init((spec.name,), "20240304", "20240304")
    assert not store.dataset_dir(spec).exists()


def test_update_observes_each_release_frontier_and_retries_missing_exchange(tmp_path):
    from ashare_quant.data.validation import DataValidator

    released = False

    def respond(endpoint, p):
        if endpoint == "margin_mkt_d":
            if p["end_date"] < "20240304":
                return pd.DataFrame()
            return pd.DataFrame({"trade_date": ["20240304"], "total_balance": [2]})
        if p["exchange"] == "BSE" and p["trade_date"] == "20240304" and not released:
            return eligibility(p["trade_date"], p["exchange"]).iloc[:0]
        return eligibility(p["trade_date"], p["exchange"])

    service, _, store = ingestion(tmp_path, respond)
    spec = get_dataset_spec("margin_secs")
    service.init((spec.name,), "20240301", "20240301")
    store.write(
        get_dataset_spec("margin_mkt_d"),
        pd.DataFrame({"trade_date": ["20240301"], "total_balance": [1]}),
    )
    names = (spec.name, "margin_mkt_d")
    results = service.update(names, "20240304", repair_gaps=True)
    by_name = {item.dataset: item for item in results}
    lag = by_name[spec.name]
    assert lag.provider_latest == "20240301" and lag.pending_dates == ("20240304",)
    assert "BSE" in lag.message and not lag.refresh_failed
    assert by_name["margin_mkt_d"].provider_latest == "20240304"
    assert store.max_date(spec) == "20240301"
    outcome = DataValidator(store, cutoff="20240304").validate_all(names, downloads=results)
    assert outcome[0].ok and outcome[0].status == "pending_publication"
    assert outcome[1].ok and outcome[1].status == "valid"
    released = True
    retried = service.update((spec.name,), "20240304")[-1]
    assert not retried.pending_dates and retried.provider_latest == "20240304"
    assert store.status(spec).rows == 6


def test_unsuccessful_sdk_response_is_not_pending_publication(tmp_path):
    def respond(_, p):
        if p["exchange"] == "BSE" and p["trade_date"] == "20240304":
            return pd.DataFrame()
        return eligibility(p["trade_date"], p["exchange"])

    service, _, store = ingestion(tmp_path, respond)
    service.init(("margin_secs",), "20240301", "20240301")
    with pytest.raises(DataValidationError, match="unverified empty"):
        service.update(("margin_secs",), "20240304")
    assert store.max_date(get_dataset_spec("margin_secs")) == "20240301"


@pytest.mark.parametrize("missing", ["20240301", "20240304"])
def test_membership_history_or_internal_hole_is_not_deferred(tmp_path, missing):
    updating = False

    def respond(_, p):
        if updating and p["exchange"] == "BSE" and p["trade_date"] == missing:
            raise TushareNoDataError("no data")
        return eligibility(p["trade_date"], p["exchange"])

    service, _, store = ingestion(tmp_path, respond)
    service.init(("margin_secs",), "20240301", "20240301")
    updating = True
    with pytest.raises(DataValidationError, match="incomplete exchanges"):
        service.update(("margin_secs",), "20240305")
    assert store.max_date(get_dataset_spec("margin_secs")) == "20240301"


def test_factor_tail_is_not_production_readiness_or_partial_pair_waiver(tmp_path):
    from ashare_quant.data.validation import DataValidator

    names = ("daily", "adj_factor")
    released = False

    def respond(endpoint, p):
        day = p["trade_date"]
        if endpoint == "adj_factor" and day == "20240304" and not released:
            raise TushareNoDataError("no data")
        codes = ["000001.SZ", "000002.SZ"]
        if endpoint == "adj_factor":
            return pd.DataFrame(
                dict(ts_code=codes[:1] if released else codes, trade_date=day, adj_factor=1.0)
            )
        return pd.DataFrame(
            dict(
                ts_code=codes,
                trade_date=day,
                open=1.0,
                high=1.0,
                low=1.0,
                close=1.0,
                vol=1.0,
                amount=1.0,
            )
        )

    service, provider, store = ingestion(tmp_path, respond)
    service.init(names, "20240301", "20240301")
    provider.calls.clear()
    updated = service.update(names, "20240304", repair_gaps=True)
    assert updated[-1].pending_dates == ("20240304",)
    assert updated[-1].provider_latest == "20240301"
    assert [p["trade_date"] for n, p in provider.calls if n == "adj_factor"] == [
        "20240304",
        "20240301",
    ]
    validator = DataValidator(store, cutoff="20240304")
    waiting = validator.validate_all(names, downloads=updated)[1]
    assert waiting.status == "pending_publication"
    assert any("checked_through=20240301" in w for w in waiting.warnings)
    assert not any("SECURITY_COVERAGE CRITICAL" in w for w in waiting.warnings)
    assert not validator.validate_all(names)[1].ok
    assert service.scan_gaps(("adj_factor",), "20240301", "20240304")[0].missing_dates == (
        "20240304",
    )
    released = True
    partial = service.update(names, "20240304")
    assert not validator.validate_all(names, downloads=partial)[1].ok
    assert not validator.validate_all(names, downloads=updated)[1].ok


def test_margin_unseeded_update_skips_calendar_dependency_and_download(tmp_path):
    service, provider, _ = ingestion(tmp_path, lambda *_: pytest.fail("unbounded request"))
    names = ("margin_secs", "margin_mkt_d", "margin_mkt_m")
    results = service.update(names, "20240304", repair_gaps=True)
    assert [r.dataset for r in results if r.skipped and "requires init" in r.message] == list(names)
    assert provider.calls == []


@pytest.mark.parametrize("bounds", [[], ["--start-date", "20240201"], ["--end-date", "20240201"]])
def test_all_dataset_cold_init_preflights_before_any_download(tmp_path, bounds):
    args = build_parser().parse_args(["data", "init", "--all-datasets", *bounds])
    service, provider, _ = ingestion(tmp_path, lambda *_: pytest.fail("unbounded request"))
    with pytest.raises(DataValidationError, match="explicit start and end"):
        service.init(selected_datasets(args), args.start_date, args.end_date)
    assert not provider.calls


def test_all_dataset_cold_update_does_not_dispatch_margin_endpoints(tmp_path, monkeypatch):
    args = build_parser().parse_args(["data", "update", "--all-datasets", "--end-date", "20240304"])
    service, provider, _ = ingestion(tmp_path, lambda *_: pytest.fail("unexpected request"))
    dispatched = []

    def record_download(spec, start, end):
        dispatched.append(spec.name)
        return DownloadResult(spec.name)

    monkeypatch.setattr(service, "_download_dataset", record_download)
    selected = selected_datasets(args)
    results = service.update(selected, args.end_date)
    margin = {"margin_mkt_d", "margin_mkt_m", "margin_secs"}
    sparse_events = {"pledge_stat", "pledge_detail", "repurchase", "stk_holdertrade"}
    gated = {
        n
        for n in selected
        if get_dataset_spec(n).fetch_mode in {"board_day", "research_observations"}
    }
    assert {r.dataset for r in results if r.skipped} == margin | gated | sparse_events
    assert set(dispatched) == set(selected) - margin - gated - sparse_events
    assert not provider.calls
