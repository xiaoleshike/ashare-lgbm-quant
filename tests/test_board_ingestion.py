"""Offline board feeds: request boundaries, durable daily slices and replay."""

from __future__ import annotations

import pandas as pd
import pytest

from ashare_quant import cli
from ashare_quant.config import load_settings
from ashare_quant.data.datasets import DEFAULT_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import (
    DataValidationError,
    TusharePermissionError,
    TushareRequestError,
)
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.validation import DataValidator

FIRST = "20250328"
NEXT = "20250331"
CODES = {"ts": "800001.TS", "dc": "BK1234.DC", "tdx": "880001.TDX", "ths": "885001.TI"}
FEEDS = (
    "ts_index",
    "ts_daily",
    "ts_member",
    "dc_index",
    "dc_daily",
    "dc_member",
    "tdx_index",
    "tdx_daily",
    "tdx_member",
    "ths_daily",
    "ths_hot",
    "dc_hot",
    "limit_list_d",
    "limit_list_ths",
)


class Boards:
    def __init__(self):
        self.calls = []
        self.override = None

    def query(self, endpoint, **params):
        self.calls.append((endpoint, params))
        if endpoint == "trade_cal":
            days = pd.date_range(params["start_date"], params["end_date"])
            return pd.DataFrame(
                {
                    "cal_date": days.strftime("%Y%m%d"),
                    "exchange": "SSE",
                    "is_open": (days.weekday < 5).astype(int),
                }
            )
        day = params["trade_date"]
        code = CODES.get(endpoint.split("_")[0], "000001.SZ")
        key = dict(ts_code=code, trade_date=day)
        if endpoint.endswith("_index"):
            rows = [dict(**key, name="A", item_size=3, idx_count=3, idx_type="概念板块")]
        elif endpoint.endswith("_daily"):
            rows = [dict(**key, close=101.0, pct_change=1.0, category="概念板块")]
        elif endpoint.endswith("_member"):
            rows = [dict(**key, con_code=f"{i:06}.SZ") for i in (1, 2, 3)]
            if endpoint != "ts_member":
                rows.append(dict(**key, con_code="000004.SZ") | {"ts_code": code.replace("1", "5")})
        elif endpoint.endswith("_hot"):
            rows = [dict(**key, rank=1, rank_time="22:30:00", data_type=params["market"])]
            if endpoint == "dc_hot":
                rows[0]["ts_code"] = "000001.SZ"
        elif endpoint == "limit_list_d":
            rows = [dict(**key, limit=params["limit_type"])]
        elif endpoint == "limit_list_ths":
            rows = [dict(**key, limit_type=params["limit_type"])]
        else:
            raise AssertionError(endpoint)
        start = params["offset"]
        page = rows[start : start + params["limit"]]
        if self.override:
            page = self.override(endpoint, params, page)
        return pd.DataFrame(page, columns=rows[0].keys()) if not page else pd.DataFrame(page)


def service(tmp_path):
    provider = Boards()
    store = ParquetDataStore(tmp_path)
    settings = load_settings("config/default.yaml")
    settings.data.tushare_page_size = 2
    return DataIngestionService(settings, store, provider), provider, store


def test_board_cli_seed_gate_and_core_isolation(tmp_path):
    svc, client, _ = service(tmp_path)
    args = cli.build_parser().parse_args(["data", "update", "--all-datasets"])
    assert set(FEEDS) <= set(cli.selected_datasets(args))
    assert not set(FEEDS).intersection(DEFAULT_DATASETS)
    assert all(get_dataset_spec(name).optional for name in FEEDS)
    with pytest.raises(DataValidationError, match="explicit start and end"):
        svc.init(FEEDS)
    result = svc.update(FEEDS, NEXT, repair_gaps=True)
    assert len(result) == len(FEEDS) and all(r.skipped for r in result)
    assert all(r.skipped for r in svc.repair_gaps(FEEDS, FIRST, NEXT))
    assert all(g.skipped for g in svc.scan_gaps(FEEDS, end_date=NEXT))
    assert not client.calls


def test_board_day_end_to_end(tmp_path):
    svc, client, store = service(tmp_path)
    svc.init(FEEDS, FIRST, FIRST)
    client.calls.clear()
    svc.update(FEEDS, NEXT, repair_gaps=True)
    assert {p["trade_date"] for e, p in client.calls if e != "trade_cal"} == {FIRST, NEXT}
    assert [p["offset"] for e, p in client.calls if e == "ts_member"] == [0, 2, 0, 2]
    assert all(
        p["idx_type"] == "概念板块"
        for e, p in client.calls
        if e in {"dc_index", "dc_daily", "tdx_index"}
    )
    assert all(p["is_new"] == "Y" for e, p in client.calls if e.endswith("_hot"))
    assert all(p["market"] == "概念板块" for e, p in client.calls if e == "ths_hot")
    for name in FEEDS:
        spec = get_dataset_spec(name)
        frame = store.read_dataset(spec)
        count = {"limit_list_d": 3, "limit_list_ths": 5, "dc_hot": 2}.get(
            name, 3 if name.endswith("_member") else 1
        )
        assert frame.groupby("trade_date").size().to_dict() == {FIRST: count, NEXT: count}
        assert not frame.duplicated(list(spec.primary_key)).any()
        assert DataValidator(store).validate_dataset(spec).ok
        if name.endswith("_member"):
            assert set(frame.ts_code) == {CODES[name.split("_")[0]]}
    assert set(store.read_dataset(get_dataset_spec("dc_hot")).request_hot_type) == {
        "人气榜",
        "飙升榜",
    }
    assert set(store.read_dataset(get_dataset_spec("limit_list_d")).limit) == {"U", "D", "Z"}
    assert not any(g.has_gaps or g.skipped for g in svc.scan_gaps(FEEDS, FIRST, NEXT))


def test_partial_ths_snapshot_must_not_replace_prior_membership(tmp_path):
    svc, client, store = service(tmp_path)
    board = get_dataset_spec("concept")
    detail = get_dataset_spec("concept_detail")
    codes = ["885001.TI", "885002.TI"]
    store.write(board, pd.DataFrame(dict(ts_code=codes, name=["one", "two"])))
    old = pd.DataFrame(dict(ts_code=codes, con_code=["000001.SZ", "000002.SZ"]))
    store.write(detail, old)
    client.query = lambda endpoint, ts_code: (
        old[old.ts_code == ts_code] if ts_code == codes[0] else pd.DataFrame()
    )
    result = svc.update((detail.name,), NEXT, refresh_snapshots=True)
    assert result[0].skipped
    pd.testing.assert_frame_equal(store.read_dataset(detail), old)


def test_initial_ths_mid_snapshot_failure_no_partial_file(tmp_path):
    svc, client, store = service(tmp_path)

    def query(endpoint, **p):
        if endpoint == "ths_index":
            return pd.DataFrame({"ts_code": ["885001.TI", "885002.TI"], "name": ["a", "b"]})
        if p["ts_code"] == "885002.TI":
            raise TushareRequestError("offline timeout")
        return pd.DataFrame({"ts_code": ["885001.TI"], "con_code": ["000001.SZ"]})

    client.query = query
    with pytest.raises(TushareRequestError, match="offline timeout"):
        svc.init(("concept_detail", "concept"), FIRST, FIRST)
    assert store.status(get_dataset_spec("concept")).rows == 2
    assert not store.status(get_dataset_spec("concept_detail")).exists


@pytest.mark.parametrize("name", ["ts_daily", "concept", "concept_detail"])
def test_columnless_first_response_is_not_empty_data(tmp_path, name):
    svc, client, store = service(tmp_path)
    original = client.query
    client.query = lambda endpoint, **p: (
        original(endpoint, **p) if endpoint == "trade_cal" else pd.DataFrame()
    )
    with pytest.raises((DataValidationError, TushareRequestError), match="empty response"):
        svc.init((name,), FIRST, FIRST)
    assert not store.status(get_dataset_spec(name)).exists


def test_latest_ths_counts_are_diagnostics_not_historical_membership(tmp_path):
    _, _, store = service(tmp_path)
    detail = get_dataset_spec("concept_detail")
    store.write(
        get_dataset_spec("concept"),
        pd.DataFrame(
            {
                "ts_code": ["885001.TI", "885002.TI", "885003.TI"],
                "name": ["a", "b", "c"],
                "count": [2, 1, 0],
            }
        ),
    )
    store.write(
        detail,
        pd.DataFrame(
            {
                "ts_code": ["885001.TI", "885004.TI"],
                "con_code": ["000001.SZ", "000001.SZ"],
            }
        ),
    )
    result = DataValidator(store).validate_dataset(detail)
    assert result.ok
    assert "missing_boards=1 sample=['885002.TI']" in result.warnings[0]
    assert "extra_boards=1 count_differences=1" in result.warnings[0]


def test_cli_incremental_uses_real_store_and_offline_client(tmp_path, monkeypatch):
    settings = load_settings("config/default.yaml")
    settings.paths.runs = tmp_path / "runs"
    settings.paths.data_quality_logs = tmp_path / "logs"
    settings.data.run_baostock_post_ingestion_check = False
    client = Boards()
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(DataIngestionService, "_get_client", lambda _: client)
    root = tmp_path / "isolated"
    args = ["data", "--storage-root", str(root)]
    datasets = ["--dataset", "ts_daily", "--dataset", "ths_daily"]
    assert cli.main([*args, "init", *datasets, "--start-date", FIRST, "--end-date", FIRST]) == 0
    assert cli.main([*args, "gaps", *datasets, "--start-date", FIRST, "--end-date", NEXT]) == 2
    assert cli.main([*args, "update", *datasets, "--end-date", NEXT]) == 0
    assert cli.main([*args, "gaps", *datasets, "--start-date", FIRST, "--end-date", NEXT]) == 0
    assert cli.main([*args, "validate", *datasets]) == 0
    assert all(p["limit"] == 3000 for e, p in client.calls if e.endswith("_daily"))
    assert ParquetDataStore(root).status(get_dataset_spec("ts_daily")).rows == 2


@pytest.mark.parametrize(
    ("endpoint", "mutate", "message"),
    [
        ("ts_daily", {"trade_date": NEXT}, "unexpected date"),
        ("ts_daily", {"close": None}, "invalid close"),
        ("dc_daily", {"close": float("inf")}, "invalid close"),
        ("tdx_daily", {"ts_code": "800001.TS"}, "board code"),
        ("dc_index", {"idx_type": "行业板块"}, "idx_type"),
        ("dc_daily", {"category": "行业板块"}, "category"),
        ("limit_list_ths", {"limit_type": "涨停池"}, "limit pool"),
        ("limit_list_d", {"limit": "U"}, "limit pool"),
        ("ts_member", {"con_code": None}, "invalid key"),
        ("tdx_index", {"idx_count": 1.5}, "count"),
        ("ths_hot", {"ts_code": "000001.SZ"}, "unexpected market"),
        ("dc_hot", {"data_type": "人气榜"}, "unexpected ranking"),
        ("dc_hot", {"rank": 0}, "invalid rank"),
    ],
)
def test_unexpected_slice_cannot_be_published(tmp_path, endpoint, mutate, message):
    svc, client, store = service(tmp_path)
    client.override = lambda e, p, rows: (
        [dict(row, **mutate) for row in rows] if e == endpoint else rows
    )
    with pytest.raises(DataValidationError, match=message):
        svc.init((endpoint,), FIRST, FIRST)
    assert not store.status(get_dataset_spec(endpoint)).exists


@pytest.mark.parametrize(
    "fault", ["request", "overlap", "schema", "oversize", "empty_http", "wrong_count"]
)
def test_pagination_failure_preserves_previous_complete_date(tmp_path, fault):
    svc, client, store = service(tmp_path)
    spec = get_dataset_spec("ts_member")
    original = client.query

    def fail(endpoint, **p):
        frame = original(endpoint, **p)
        if endpoint == spec.name and p["trade_date"] == NEXT and p["offset"] == 2:
            if fault == "request":
                raise TushareRequestError("offline timeout")
            if fault == "overlap":
                return frame.assign(con_code="000001.SZ")
            if fault == "schema":
                return frame.assign(other=42)
            if fault == "oversize":
                return pd.concat([frame] * 3)
            if fault == "empty_http":
                return pd.DataFrame()
            return frame.iloc[:0]
        return frame

    client.query = fail
    with pytest.raises((TushareRequestError, DataValidationError)):
        svc.init((spec.name,), FIRST, NEXT)
    assert store.status(spec).rows == 3 and store.max_date(spec) == FIRST
    client.query = original
    svc.update((spec.name,), NEXT)
    assert store.status(spec).rows == 6 and store.max_date(spec) == NEXT


def test_empty_day_remains_gap_and_repair_respects_seed(tmp_path):
    svc, client, store = service(tmp_path)
    spec = get_dataset_spec("ths_daily")
    client.override = lambda e, p, rows: [] if p["trade_date"] == NEXT else rows
    svc.init((spec.name,), FIRST, "20250402")
    assert svc.scan_gaps((spec.name,), FIRST, "20250402")[0].missing_dates == (NEXT,)
    assert svc.repair_gaps((spec.name,), FIRST, NEXT)[0].message == "repaired gaps=0 remaining=1"
    client.override = None
    client.calls.clear()
    svc.update((spec.name,), "20250403", repair_gaps=True)
    assert [p["trade_date"] for e, p in client.calls if e == spec.name] == [
        NEXT,
        "20250401",
        "20250402",
        "20250403",
    ]
    assert not svc.scan_gaps((spec.name,), FIRST, "20250403")[0].has_gaps
    assert store.status(spec).rows == 5


def test_inception_and_missing_calendar(tmp_path):
    svc, client, store = service(tmp_path)
    svc.init(("ts_daily",), "20250326", FIRST)
    assert [p["trade_date"] for e, p in client.calls if e == "ts_daily"] == [FIRST]
    assert svc.scan_gaps(("ts_daily",), "20250326", FIRST)[0].expected_dates == 1
    with pytest.raises(DataValidationError, match="trade_cal"):
        svc.scan_gaps(("ts_daily",), FIRST, NEXT)


@pytest.mark.parametrize("feed", ["ts_member", "tdx_member", "dc_member"])
def test_daily_member_directory_not_current_ths(tmp_path, feed):
    svc, client, store = service(tmp_path)

    def omit(endpoint, p, rows):
        if endpoint != feed:
            return rows
        if feed == "dc_member":
            return [dict(r, ts_code="BK1111.DC") for r in rows]
        return [r for r in rows if r["con_code"] != "000003.SZ"]

    client.override = omit
    with pytest.raises(DataValidationError, match="incomplete membership"):
        svc.init((feed,), FIRST, FIRST)
    assert not store.status(get_dataset_spec(feed)).exists
    assert all(not e.startswith("ths_") for e, p in client.calls)


def test_overlapping_update_omitting_prior_key_preserves_partition(tmp_path):
    svc, client, store = service(tmp_path)
    spec = get_dataset_spec("ts_daily")
    svc.init((spec.name,), FIRST, FIRST)
    path = next(store.dataset_dir(spec).rglob("*.parquet"))
    original = path.read_bytes()
    client.override = lambda e, p, rows: [dict(r, ts_code="800002.TS") for r in rows]
    with pytest.raises(DataValidationError, match="refetch omits"):
        svc.update((spec.name,), NEXT)
    assert path.read_bytes() == original
    client.override = lambda e, p, rows: [dict(r, close=102.5) for r in rows]
    svc.update((spec.name,), NEXT)
    assert store.read_dataset(spec).close.tolist() == [102.5, 102.5]


def test_no_partial_hot_lists_or_unverified_permissions(tmp_path):
    svc, client, store = service(tmp_path)

    def partial(e, p, rows):
        return [] if p["hot_type"] == "飙升榜" else rows

    client.override = partial
    with pytest.raises(DataValidationError, match="incomplete dc_hot"):
        svc.init(("dc_hot",), FIRST, FIRST)

    def denied(e, p, rows):
        if p["hot_type"] == "飙升榜":
            raise TusharePermissionError("denied")
        return rows

    client.override = denied
    result = svc.init(("dc_hot",), FIRST, FIRST)[-1]
    assert result.skipped and "denied" in result.message
    assert not store.status(get_dataset_spec("dc_hot")).exists


def test_page_budget_and_unverified_daily_response(tmp_path, monkeypatch):
    svc, client, store = service(tmp_path)
    monkeypatch.setattr("ashare_quant.data.board_feeds.MAX_PAGES", 1)
    with pytest.raises(DataValidationError, match="page budget"):
        svc.init(("ts_member",), FIRST, FIRST)
    assert not store.status(get_dataset_spec("ts_member")).exists
    client.override = lambda e, p, rows: (
        [dict(r, ts_code="888888.TS") for r in rows] if e == "ts_member" else rows
    )
    monkeypatch.setattr("ashare_quant.data.board_feeds.MAX_PAGES", 2)
    with pytest.raises(DataValidationError, match="unknown board"):
        svc.init(("ts_member",), FIRST, FIRST)
