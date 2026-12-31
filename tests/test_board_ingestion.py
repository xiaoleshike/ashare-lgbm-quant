"""Offline board feeds: request boundaries, durable daily slices and replay."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from ashare_quant import cli
from ashare_quant.config import load_settings
from ashare_quant.data.datasets import DEFAULT_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import (
    DataValidationError,
    TushareNoDataError,
    TusharePermissionError,
    TushareRequestError,
)
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.validation import DataValidator
from ashare_quant.orchestration import scheduler
from ashare_quant.utils.manifest import file_sha256

FIRST = "20250328"
NEXT = "20250331"
CODES = {"ts": "800001.TS", "dc": "BK1234.DC", "tdx": "880001.TDX", "ths": "885001.TI"}
FEEDS = (
    "ts_index",
    "ts_daily",
    "ts_member",
    "tdx_index",
    "tdx_daily",
    "tdx_member",
    "ths_daily",
    "ths_hot",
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
            if "ts_code" in params:
                rows = [row for row in rows if row["ts_code"] == params["ts_code"]]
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


@pytest.mark.parametrize("legacy", [False, True])
def test_board_day_end_to_end(tmp_path, legacy, request):
    if legacy:
        request.getfixturevalue("legacy_eastmoney")
    svc, client, store = service(tmp_path)
    feeds = FEEDS + ("dc_index", "dc_daily", "dc_member", "dc_hot") if legacy else FEEDS
    svc.init(feeds, FIRST, FIRST)
    client.calls.clear()
    svc.update(feeds, NEXT, repair_gaps=True)
    assert {p["trade_date"] for e, p in client.calls if e != "trade_cal"} == {FIRST, NEXT}
    assert [p["offset"] for e, p in client.calls if e == "ts_member"] == [0, 2, 0, 2]
    assert all(
        p["idx_type"] == "概念板块"
        for e, p in client.calls
        if e in {"dc_index", "dc_daily", "tdx_index"}
    )
    assert all(p["is_new"] == "Y" for e, p in client.calls if e.endswith("_hot"))
    assert all(p["market"] == "概念板块" for e, p in client.calls if e == "ths_hot")
    for name in feeds:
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
    if legacy:
        assert set(store.read_dataset(get_dataset_spec("dc_hot")).request_hot_type) == {
            "人气榜",
            "飙升榜",
        }
    else:
        assert not any(e.startswith("dc_") for e, _ in client.calls)
    assert set(store.read_dataset(get_dataset_spec("limit_list_d")).limit) == {"U", "D", "Z"}
    assert not any(g.has_gaps or g.skipped for g in svc.scan_gaps(feeds, FIRST, NEXT))


def test_ths_daily_suffixes_remain_distinct_across_pages_and_replay(tmp_path):
    svc, client, store = service(tmp_path)
    original = client.query
    codes = ["700050.TI", "700050B.TI", "700090R.TI", "885001.TI"]

    def query(endpoint, **p):
        if endpoint != "ths_daily":
            return original(endpoint, **p)
        frame = pd.DataFrame(dict(ts_code=codes, trade_date=p["trade_date"], close=100.0))
        return frame.iloc[p["offset"] : p["offset"] + p["limit"]]

    client.query = query
    spec = get_dataset_spec("ths_daily")
    svc.init((spec.name,), FIRST, FIRST)
    svc.update((spec.name,), FIRST)
    assert sorted(store.read_dataset(spec).ts_code) == sorted(codes)
    assert DataValidator(store).validate_dataset(spec).ok


@pytest.mark.parametrize("code", ["700050X.TI", "700050BR.TI", "700050R.SH", "885001B.TI"])
def test_ths_unverified_suffix_or_market_rejected(tmp_path, code):
    svc, client, store = service(tmp_path)
    client.override = lambda e, p, rows: [dict(row, ts_code=code) for row in rows]
    with pytest.raises(DataValidationError, match="unexpected board code"):
        svc.init(("ths_daily",), FIRST, FIRST)
    assert not store.status(get_dataset_spec("ths_daily")).exists


def test_partial_ths_snapshot_must_not_replace_prior_membership(tmp_path):
    svc, client, store = service(tmp_path)
    board = get_dataset_spec("concept")
    detail = get_dataset_spec("concept_detail")
    codes = ["885001.TI", "885002.TI"]
    store.write(board, pd.DataFrame(dict(ts_code=codes, name=["one", "two"])))
    old = pd.DataFrame(dict(ts_code=codes, con_code=["000001.SZ", "000002.SZ"]))
    store.write(detail, old)
    client.query = lambda endpoint, ts_code, **params: old.loc[
        old.ts_code.eq(ts_code) & (ts_code == codes[0])
    ].assign(trade_date=params["trade_date"])
    result = svc.update((detail.name,), NEXT, refresh_snapshots=True)
    assert result[0].skipped
    assert f"missing ths_member snapshot for {codes[1]} on {NEXT}" in result[0].message
    pd.testing.assert_frame_equal(store.read_dataset(detail), old)


@pytest.fixture
def ths_refresh(tmp_path, monkeypatch):
    settings = load_settings("config/default.yaml")
    settings.paths.runs = tmp_path / "runs"
    settings.paths.data_quality_logs = tmp_path / "logs"
    settings.paths.parquet_store = tmp_path / "raw"
    settings.data.run_baostock_post_ingestion_check = False
    store = ParquetDataStore(settings.paths.parquet_store)
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame(dict(exchange="SSE", cal_date=["20261222", "20261223"], is_open=1)),
    )
    codes = ["883300.TI", "886109.TI", "886110.TI"]
    boards = pd.DataFrame(dict(ts_code=codes, name=["a", "b", "c"], count=[1, 101, 1]))
    store.write(get_dataset_spec("concept"), boards)
    store.write(
        get_dataset_spec("concept_detail"),
        pd.DataFrame(dict(ts_code=codes, con_code="000001.SZ", trade_date="20261221")),
    )
    client = Boards()
    client.problem = "empty"

    def query(endpoint, **params):
        client.calls.append((endpoint, params))
        if endpoint == "ths_index":
            if client.problem == "directory":
                raise TushareRequestError("directory unavailable")
            return boards
        assert endpoint == "ths_member" and params["trade_date"] == "20261222"
        code = params["ts_code"]
        count = 1
        if code == codes[1]:
            if client.problem == "timeout":
                raise TushareRequestError("timeout")
            count = 0 if client.problem == "empty" else 101
        return pd.DataFrame(
            dict(
                ts_code=code,
                con_code=[f"{i:06}.SZ" for i in range(2, count + 2)],
                trade_date=params["trade_date"],
            )
        )

    client.query = query
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda *_: None)
    monkeypatch.setattr(DataIngestionService, "_get_client", lambda _: client)
    return settings, store, client


@pytest.mark.parametrize("problem", ["empty", "directory", "timeout"])
def test_forced_cli_refresh_cannot_pass_with_prior_snapshot(ths_refresh, problem, capsys):
    settings, store, client = ths_refresh
    client.problem = problem
    spec = get_dataset_spec("concept_detail")
    path = store.dataset_dir(spec) / "snapshot=latest/data.parquet"
    before = path.read_bytes()
    args = [
        "data",
        "update",
        "--dataset",
        "concept_detail",
        "--dataset",
        "concept",
        "--end-date",
        "20261222",
        "--refresh-snapshots",
        "--repair-gaps",
    ]
    assert cli.main(args) == 1
    assert path.read_bytes() == before
    err = capsys.readouterr().err
    assert "concept_detail" in err
    if problem == "empty":
        assert "886109.TI" in err and "coverage=2/3" in err
        assert client.calls[-1][1]["ts_code"] == "886110.TI"
    if problem == "directory":
        assert [e for e, _ in client.calls] == ["ths_index"]
    events = [
        json.loads(line)
        for file in settings.paths.data_quality_logs.rglob("errors.jsonl")
        for line in file.read_text().splitlines()
    ]
    assert any(e["severity"] == "error" and e["dataset"] == spec.name for e in events)
    client.problem = None
    assert cli.main(args) == 0
    saved = store.read_dataset(spec)
    assert len(saved) == 103 and set(saved.trade_date) == {"20261222"}


def test_ths_policy_skip_is_not_an_attempted_refresh_failure(ths_refresh):
    settings, _, client = ths_refresh
    settings.data.snapshot_refresh_policy = "manual"
    assert (
        cli.main(
            [
                "data",
                "update",
                "--dataset",
                "concept_detail",
                "--end-date",
                "20261222",
                "--repair-gaps",
            ]
        )
        == 0
    )
    assert client.calls == []


def test_ths_quarantine_is_complete_isolated_and_idempotent(ths_refresh):
    settings, store, client = ths_refresh
    svc = DataIngestionService(settings, store, client)
    spec = get_dataset_spec("concept_detail")
    old = store.read_dataset(spec)
    root = store.root / "_quarantine/ths_member/20261222"
    for _ in range(2):
        (result,) = svc.update((spec.name,), "20261222", refresh_snapshots=True)
        assert result.refresh_failed and result.rows_written == 0
        (manifest,) = root.glob("*/manifest.json")
        assert str(manifest.parent) in result.message
    info = json.loads(manifest.read_bytes())
    assert info["status"] == "INCOMPLETE"
    assert info["trade_date"] == "20261222"
    assert info["gaps"] == {"886109.TI": "EMPTY_RESPONSE"}
    assert info["expected_boards"] == 3 and info["covered_boards"] == 2
    for name in ["members.parquet", "directory.parquet"]:
        assert file_sha256(manifest.parent / name) == info["files"][name]
    partial = pd.read_parquet(manifest.parent / "members.parquet")
    assert set(partial.ts_code) == {"883300.TI", "886110.TI"}
    assert set(partial.trade_date) == {"20261222"} and len(partial) == info["rows"] == 2
    pd.testing.assert_frame_equal(store.read_dataset(spec), old)
    assert store.status(spec).rows == len(old)
    assert DataValidator(store).validate_dataset(spec).ok
    (manifest.parent / "members.parquet").write_bytes(b"damaged")
    with pytest.raises(DataValidationError, match="quarantine"):
        svc.update((spec.name,), "20261222", refresh_snapshots=True)
    assert (manifest.parent / "members.parquet").read_bytes() == b"damaged"
    pd.testing.assert_frame_equal(store.read_dataset(spec), old)


def test_ths_quarantine_does_not_treat_interrupted_board_as_empty(ths_refresh):
    settings, store, client = ths_refresh
    client.problem = "timeout"
    svc = DataIngestionService(settings, store, client)
    (result,) = svc.update(("concept_detail",), "20261222", refresh_snapshots=True)
    assert result.refresh_failed
    (manifest,) = (store.root / "_quarantine/ths_member/20261222").glob("*/manifest.json")
    info = json.loads(manifest.read_bytes())
    assert info["gaps"] == {"886109.TI": "REQUEST_FAILED", "886110.TI": "NOT_ATTEMPTED"}
    assert info["rows"] == 1


def test_ths_quarantine_refuses_redirection_into_canonical_store(ths_refresh):
    settings, store, client = ths_refresh
    spec = get_dataset_spec("concept_detail")
    (store.root / "_quarantine").symlink_to(store.dataset_dir(spec), target_is_directory=True)
    with pytest.raises(DataValidationError, match="redirected"):
        DataIngestionService(settings, store, client).update(
            (spec.name,), "20261222", refresh_snapshots=True
        )
    assert not (store.dataset_dir(spec) / "ths_member").exists()


def test_ths_invalid_stored_directory_cannot_shrink_required_set(ths_refresh):
    settings, store, client = ths_refresh
    boards = get_dataset_spec("concept")
    path = store.dataset_dir(boards) / "snapshot=latest/data.parquet"
    corrupted = pd.read_parquet(path)
    corrupted.loc[1, "ts_code"] = None
    corrupted.to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="directory"):
        DataIngestionService(settings, store, client).update(
            ("concept_detail",), "20261222", refresh_snapshots=True
        )
    assert not client.calls


def test_full_update_records_missing_ths_board_as_failed(ths_refresh, monkeypatch):
    settings, store, _ = ths_refresh
    monkeypatch.setattr(scheduler, "ALL_DATASETS", ("concept", "concept_detail"))
    result = scheduler.FullDataUpdateScheduler(
        settings=settings,
        config_path=Path("config/default.yaml"),
        raw_store=store,
        runs_root=settings.paths.runs,
        lock_path=settings.paths.runs / ".production.lock",
        now=lambda: datetime(2026, 12, 23, 4, 0, tzinfo=UTC),
    ).run(invocation_source="systemd_timer")
    assert result.status == "failed" and result.exit_code == 1
    assert "886109.TI" in result.error_message and "20261222" in result.error_message
    manifest = next(settings.paths.runs.glob(f"*/{result.pipeline_run_id}/manifest.json"))
    run = json.loads(manifest.read_text())
    assert run["status"] == "failed"
    assert run["stages"][1]["status"] == "failed"
    detail = run["stages"][0]["result"]["datasets"][-1]
    assert detail["refresh_failed"] and detail["rows_written"] == 0


def test_initial_ths_mid_snapshot_failure_no_partial_file(tmp_path):
    svc, client, store = service(tmp_path)

    def query(endpoint, **p):
        if endpoint == "ths_index":
            return pd.DataFrame({"ts_code": ["885001.TI", "885002.TI"], "name": ["a", "b"]})
        if p["ts_code"] == "885002.TI":
            raise TushareRequestError("offline timeout")
        return pd.DataFrame(
            {"ts_code": ["885001.TI"], "con_code": ["000001.SZ"], "trade_date": [FIRST]}
        )

    client.query = query
    with pytest.raises(TushareRequestError, match="offline timeout"):
        svc.init(("concept_detail", "concept"), FIRST, FIRST)
    assert store.status(get_dataset_spec("concept")).rows == 2
    assert not store.status(get_dataset_spec("concept_detail")).exists


def test_ths_snapshot_binds_scheduler_cutoff_before_paging(tmp_path):
    svc, client, store = service(tmp_path)
    detail = get_dataset_spec("concept_detail")
    code = "883300.TI"
    store.write(get_dataset_spec("concept"), pd.DataFrame([{"ts_code": code, "name": "index"}]))
    store.write(detail, pd.DataFrame([{"ts_code": code, "con_code": "000003.SZ"}]))
    members = pd.DataFrame(
        {"ts_code": code, "con_code": ["000001.SZ", "600000.SH"], "trade_date": FIRST}
    )

    def query(endpoint, **params):
        client.calls.append((endpoint, params))
        if "trade_date" not in params:
            # A board alone returns repeated constituent keys across sessions.
            return pd.concat([members.assign(trade_date=NEXT), members], ignore_index=True)
        assert endpoint == "ths_member" and params["ts_code"] == code
        assert params["trade_date"] == FIRST and params["limit"] == 2
        assert "trade_date" in params["fields"].split(",")
        page = members.iloc[params["offset"] : params["offset"] + params["limit"]].copy()
        page.attrs["has_more"] = len(page) == params["limit"]
        return page

    client.query = query
    gap, refresh = svc.update((detail.name,), FIRST, refresh_snapshots=True, repair_gaps=True)
    assert gap.skipped and "gap detection is not defined" in gap.message
    assert refresh.rows_written == 2 and not refresh.skipped
    assert [params["offset"] for _, params in client.calls] == [0, 2]
    pd.testing.assert_frame_equal(store.read_dataset(detail), members)
    assert DataValidator(store).validate_dataset(detail).ok
    with pytest.raises(DataValidationError, match="backdate"):
        svc.init((detail.name,), "20250327", "20250327")
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    "problem",
    [
        "wrong_day",
        "missing_day",
        "wrong_board",
        "null",
        "blank",
        "repeat",
        "no_schema",
        "empty_missing_key",
        "short",
    ],
)
def test_ths_snapshot_invalid_page_preserves_prior_bytes(tmp_path, problem):
    svc, client, store = service(tmp_path)
    spec = get_dataset_spec("concept_detail")
    code = "883300.TI"
    store.write(get_dataset_spec("concept"), pd.DataFrame([{"ts_code": code, "name": "index"}]))
    store.write(spec, pd.DataFrame([{"ts_code": code, "con_code": "000003.SZ"}]))
    path = store.dataset_dir(spec) / "snapshot=latest/data.parquet"
    before = path.read_bytes()

    def query(endpoint, **params):
        if params.get("offset", 0) == 0:
            return pd.DataFrame(
                {"ts_code": code, "con_code": ["000001.SZ", "600000.SH"], "trade_date": FIRST}
            )
        row = pd.DataFrame([{"ts_code": code, "con_code": "000002.SZ", "trade_date": FIRST}])
        if problem == "missing_day":
            return row.drop(columns="trade_date")
        if problem == "no_schema":
            return pd.DataFrame()
        if problem == "empty_missing_key":
            return row.drop(columns="con_code").head(0)
        if problem == "short":
            row.attrs["has_more"] = True
            return row
        return row.assign(
            **{
                "wrong_day": {"trade_date": NEXT},
                "wrong_board": {"ts_code": "885001.TI"},
                "null": {"con_code": None},
                "blank": {"con_code": "  "},
                "repeat": {"con_code": "000001.SZ"},
            }[problem]
        )

    client.query = query
    with pytest.raises(DataValidationError):
        svc.update((spec.name,), FIRST, refresh_snapshots=True)
    assert path.read_bytes() == before


def test_ths_unverified_tail_cannot_publish_full_first_page(tmp_path):
    svc, client, store = service(tmp_path)
    spec = get_dataset_spec("concept_detail")
    code = "883300.TI"
    store.write(get_dataset_spec("concept"), pd.DataFrame([{"ts_code": code, "name": "index"}]))

    def query(endpoint, **params):
        if params["offset"]:
            raise TushareNoDataError("no data")
        return pd.DataFrame(
            {"ts_code": code, "con_code": ["000001.SZ", "600000.SH"], "trade_date": FIRST}
        )

    client.query = query
    with pytest.raises(TushareNoDataError):
        svc.init((spec.name,), FIRST, FIRST)
    assert not store.status(spec).exists
    (manifest,) = (store.root / "_quarantine/ths_member" / FIRST).glob("*/manifest.json")
    info = json.loads(manifest.read_bytes())
    assert info["covered_boards"] == info["rows"] == 0
    assert info["gaps"] == {code: "REQUEST_FAILED"}
    assert pd.read_parquet(manifest.parent / "members.parquet").empty


@pytest.mark.parametrize("days", [[FIRST, NEXT], ["20250230"] * 2, [None, None], [FIRST, None]])
def test_ths_snapshot_rejects_mixed_or_invalid_dates_on_readback(tmp_path, days):
    _, _, store = service(tmp_path)
    spec = get_dataset_spec("concept_detail")
    store.write(
        spec,
        pd.DataFrame(
            {
                "ts_code": ["883300.TI", "885001.TI"],
                "con_code": ["000001.SZ", "000002.SZ"],
                "trade_date": days,
            }
        ),
    )
    assert not DataValidator(store).validate_dataset(spec).ok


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
    assert "legacy ths_member snapshot: trade_date unverified" in result.warnings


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
        ("ths_daily", {"ts_code": "800001.TS"}, r"board code.*800001\.TS"),
        ("dc_index", {"idx_type": "行业板块"}, "idx_type"),
        ("dc_daily", {"category": "行业板块"}, "category"),
        ("limit_list_ths", {"limit_type": "涨停池"}, "limit pool"),
        ("limit_list_d", {"limit": "U"}, "limit pool"),
        ("ts_member", {"con_code": None}, "invalid key"),
        ("tdx_index", {"idx_count": 1.5}, "count"),
        ("ths_hot", {"ts_code": "000001.SZ"}, "unexpected market"),
        ("ths_hot", {"ts_code": "700050B.TI"}, "unexpected market"),
        ("dc_hot", {"data_type": "人气榜"}, "unexpected ranking"),
        ("dc_hot", {"rank": 0}, "invalid rank"),
    ],
)
def test_unexpected_slice_cannot_be_published(tmp_path, endpoint, mutate, message, request):
    if endpoint.startswith("dc_"):
        request.getfixturevalue("legacy_eastmoney")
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
def test_daily_member_directory_not_current_ths(tmp_path, feed, request):
    if feed == "dc_member":
        request.getfixturevalue("legacy_eastmoney")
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


@pytest.mark.parametrize("feed", ["dc_member", "ts_member"])
def test_member_slices_keep_full_day_below_offset_ceiling(tmp_path, monkeypatch, feed, request):
    if feed == "dc_member":
        request.getfixturevalue("legacy_eastmoney")
    svc, client, store = service(tmp_path)
    monkeypatch.setattr("ashare_quant.data.board_feeds.MAX_OFFSET", 2)
    prefix = feed.split("_")[0]
    codes = [CODES[prefix], CODES[prefix].replace("1", "5")]
    original = client.query

    def query(endpoint, **p):
        if endpoint == "trade_cal":
            return original(endpoint, **p)
        client.calls.append((endpoint, p))
        assert p["trade_date"] == FIRST and p["offset"] <= 2
        if endpoint == f"{prefix}_index":
            frame = pd.DataFrame(dict(ts_code=codes, name=codes, trade_date=FIRST))
            if prefix == "dc":
                frame["idx_type"] = "概念板块"
            else:
                frame["count"] = 2
        else:
            assert endpoint == feed and p.get("ts_code") in codes
            frame = pd.DataFrame(
                dict(ts_code=p["ts_code"], trade_date=FIRST, con_code=["000001.SZ", "000002.SZ"])
            )
        return frame.iloc[p["offset"] : p["offset"] + p["limit"]]

    client.query = query
    svc.init((feed,), FIRST, FIRST)
    assert [(p["ts_code"], p["offset"]) for e, p in client.calls if e == feed] == [
        (code, offset) for code in codes for offset in (0, 2)
    ]
    spec = get_dataset_spec(feed)
    assert store.read_dataset(spec).groupby("ts_code").size().to_dict() == dict.fromkeys(codes, 2)
    assert DataValidator(store).validate_dataset(spec).ok


@pytest.mark.parametrize(
    "fault", ["missing", "wrong_board", "schema", "overlap", "timeout", "no_page"]
)
@pytest.mark.usefixtures("legacy_eastmoney")
def test_dc_scoped_failure_cannot_replace_previous_day(tmp_path, fault):
    svc, client, store = service(tmp_path)
    spec = get_dataset_spec("dc_member")
    svc.init((spec.name,), FIRST, FIRST)
    path = next(store.dataset_dir(spec).rglob("*.parquet"))
    before = path.read_bytes()
    original = client.query
    offsets = []

    def query(endpoint, **p):
        if endpoint == "dc_index" and p["offset"] == 0:
            frame = original(endpoint, **p)
            return pd.concat([frame, frame.assign(ts_code="BK9999.DC")], ignore_index=True)
        if endpoint != spec.name or p.get("ts_code") != "BK9999.DC":
            return original(endpoint, **p)
        offsets.append(p["offset"])
        rows = pd.DataFrame(
            dict(ts_code="BK9999.DC", trade_date=FIRST, con_code=["000006.SZ", "000007.SZ"])
        )
        if fault == "missing":
            return rows.iloc[:0]
        if fault == "wrong_board":
            return rows.assign(ts_code="BK8888.DC")
        if fault == "schema":
            return rows.iloc[:1].assign(extra=1)
        if not p["offset"] or fault == "overlap":
            return rows
        if fault == "timeout":
            raise TushareRequestError("timeout")
        raise TushareNoDataError("unverified terminal page")

    client.query = query
    with pytest.raises((DataValidationError, TushareRequestError)):
        svc.init((spec.name,), FIRST, FIRST)
    assert offsets == ([0] if fault in ("missing", "wrong_board", "schema") else [0, 2])
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["none", "missing", "overlap", "timeout"])
def test_tdx_mixed_page_ceiling_restarts_only_on_exhaustion(tmp_path, monkeypatch, fault):
    svc, client, store = service(tmp_path)
    spec = get_dataset_spec("tdx_member")
    svc.init((spec.name,), FIRST, FIRST)
    path = next(store.dataset_dir(spec).rglob("*.parquet"))
    before = path.read_bytes()
    client.calls.clear()
    # Three concept rows fit; the fourth mixed-feed row consumes the final slot.
    monkeypatch.setattr("ashare_quant.data.board_feeds.MAX_OFFSET", 2)

    def override(endpoint, params, rows):
        if endpoint != spec.name:
            return rows
        if "ts_code" in params:
            return [] if fault == "missing" else rows
        if not params["offset"]:
            return [dict(r, con_code="000099.SZ") if i == 0 else r for i, r in enumerate(rows)]
        if fault == "timeout":
            raise TushareRequestError("timeout")
        if fault == "overlap":
            rows[0]["con_code"] = "000002.SZ"
        return rows

    client.override = override
    if fault == "none":
        svc.init((spec.name,), FIRST, FIRST)
        assert set(store.read_dataset(spec).con_code) == {"000001.SZ", "000002.SZ", "000003.SZ"}
    else:
        with pytest.raises((DataValidationError, TushareRequestError)):
            svc.init((spec.name,), FIRST, FIRST)
        assert path.read_bytes() == before
    calls = [(p.get("ts_code"), p["offset"]) for e, p in client.calls if e == spec.name]
    assert calls[:2] == [(None, 0), (None, 2)]
    rest = {"none": [0, 2], "missing": [0], "timeout": [], "overlap": []}
    assert calls[2:] == [(CODES["tdx"], offset) for offset in rest[fault]]


@pytest.mark.usefixtures("legacy_eastmoney")
def test_dc_single_board_never_sends_offset_over_limit(tmp_path, monkeypatch):
    svc, client, store = service(tmp_path)
    monkeypatch.setattr("ashare_quant.data.board_feeds.MAX_OFFSET", 0)
    with pytest.raises(DataValidationError, match="offset"):
        svc.init(("dc_member",), FIRST, FIRST)
    assert [p["offset"] for e, p in client.calls if e == "dc_member"] == [0]
    assert not store.status(get_dataset_spec("dc_member")).exists


@pytest.mark.usefixtures("legacy_eastmoney")
def test_dc_large_day_is_stored_once_without_global_offset(tmp_path):
    svc, client, store = service(tmp_path)
    svc._settings.data.tushare_page_size = 6000
    original = client.query
    boards = [f"BK{i:04}.DC" for i in range(1, 19)]
    stocks = [f"{i:06}.SZ" for i in range(6000)]
    offsets = []

    def query(endpoint, **p):
        if endpoint == "trade_cal":
            return original(endpoint, **p)
        assert p["trade_date"] == FIRST
        if endpoint == "dc_index":
            return pd.DataFrame(
                dict(ts_code=boards, name=boards, trade_date=FIRST, idx_type="概念板块")
            )
        assert endpoint == "dc_member" and p["ts_code"] in boards
        assert p["limit"] == 6000
        offsets.append((p["ts_code"], p["offset"]))
        return pd.DataFrame(dict(ts_code=p["ts_code"], trade_date=FIRST, con_code=stocks)).iloc[
            p["offset"] :
        ]

    client.query = query
    svc.init(("dc_member",), FIRST, FIRST)
    assert offsets == [(code, offset) for code in boards for offset in (0, 6000)]
    spec = get_dataset_spec("dc_member")
    assert store.status(spec).rows == 108000
    assert DataValidator(store).validate_dataset(spec).ok


def test_ts_published_count_kept_and_checked_against_members(tmp_path):
    svc, client, store = service(tmp_path)

    def current_count(endpoint, params, rows):
        if endpoint == "ts_index":
            for row in rows:
                row["count"] = row.pop("item_size")
        return rows

    client.override = current_count
    svc.init(("ts_index", "ts_member"), FIRST, FIRST)
    directory = store.read_dataset(get_dataset_spec("ts_index"))
    assert directory.loc[0, "count"] == directory.loc[0, "item_size"] == 3
    client.override = lambda e, p, rows: (
        [dict(row, count=2) for row in rows] if e == "ts_index" else rows
    )
    with pytest.raises(DataValidationError, match="count"):
        svc.init(("ts_member",), NEXT, NEXT)
    assert store.max_date(get_dataset_spec("ts_member")) == FIRST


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


@pytest.mark.usefixtures("legacy_eastmoney")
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
