"""Exercise the real client and Requests preparation with an offline HTTP adapter."""

from __future__ import annotations

import hashlib
import json
import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from pydantic import SecretStr

from ashare_quant import cli
from ashare_quant.config import AppSettings
from ashare_quant.data import board_rankings, research_feeds, research_transport, tushare_client
from ashare_quant.data.datasets import ALL_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import (
    DataValidationError,
    TushareNoDataError,
    TushareParameterError,
    TusharePermissionError,
    TushareRequestError,
)
from ashare_quant.data.ingestion import DataIngestionService, DownloadResult
from ashare_quant.data.research_transport import ResearchTransport
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.tushare_client import TushareClient, TushareClientConfig

DAY = "20260127"
FIXTURE = "offline-fixture-only"
ECHO = f"unreviewed provider text {FIXTURE}"
TABLE = {"fields": ["ts_code", "trade_date"], "items": [["000001.SZ", DAY]]}


@dataclass
class Wire:
    replies: list[object] = field(default_factory=list)
    calls: list[dict[str, object]] = field(default_factory=list)
    delays: list[float] = field(default_factory=list)


@pytest.fixture(autouse=True)
def wire(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> Wire:
    # CLI tests can leave a root handler bound to a closed capture stream.
    # Capture the actual retry record and exception on this test's own handler.
    monkeypatch.setattr(tushare_client.LOGGER, "handlers", [caplog.handler])
    monkeypatch.setattr(tushare_client.LOGGER, "propagate", False)
    monkeypatch.setattr(cli, "configure_logging", lambda *_: None)
    state = Wire()
    original: Callable[..., requests.Response] = requests.Session.request

    def request(session: requests.Session, method: str, url: str, **kwargs: object) -> object:
        if session.trust_env or kwargs.get("allow_redirects") is not False:
            pytest.fail("environment or redirects enabled")
        return original(session, method, url, **kwargs)

    def send(
        adapter: requests.adapters.HTTPAdapter, request: requests.PreparedRequest, **kwargs: object
    ) -> requests.Response:
        assert request.method == "POST" and request.url == "https://api.tushare.pro/"
        assert adapter.max_retries.total == 0
        assert kwargs["verify"] is True and not kwargs["proxies"] and kwargs["stream"] is True
        assert kwargs["timeout"] == (5, 30)
        assert request.headers["Content-Type"] == "application/json"
        assert request.headers["Accept-Encoding"] == "identity"
        assert "Authorization" not in request.headers
        assert isinstance(request.body, bytes)
        body = json.loads(request.body)
        assert body.pop("token") == FIXTURE
        state.calls.append(body)
        reply = state.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, requests.Response):
            return reply
        response = requests.Response()
        response.status_code = reply if isinstance(reply, int) else 200
        response.raw = BytesIO(reply if isinstance(reply, bytes) else json.dumps(reply).encode())
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    monkeypatch.setattr(
        tushare_client, "time", SimpleNamespace(monotonic=lambda: 100, sleep=state.delays.append)
    )
    return state


def _client(attempts: int = 1) -> TushareClient:
    config = TushareClientConfig(
        retry_attempts=attempts,
        rate_limit_per_minute=120,
        request_interval_seconds=0,
        backoff_base_seconds=0,
        backoff_max_seconds=0,
    )
    return TushareClient(FIXTURE, config, api_factory=ResearchTransport)


def test_cli_paged_seed_and_explicit_only_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wire: Wire
) -> None:
    settings = AppSettings(tushare_token=SecretStr(FIXTURE))
    settings.paths.runs = tmp_path / "runs"
    settings.paths.data_quality_logs = tmp_path / "logs"
    settings.data.tushare_page_size = 1
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    store = ParquetDataStore(tmp_path / "raw")
    spec = get_dataset_spec("stock_st")
    args = ["data", "--storage-root", str(store.root)]
    scope = ["--dataset", spec.name, "--end-date", DAY]
    pages = [
        {
            "code": 0,
            "data": {
                "fields": list(research_feeds.FEEDS[spec.name].columns),
                "items": [[code, DAY, "ST", "risk"]],
                "has_more": more,
            },
        }
        for code, more in (("000001.SZ", True), ("600000.SH", False))
    ]
    wire.replies.extend(pages * 2)
    assert cli.main([*args, "init", *scope, "--start-date", DAY]) == 0
    before = store.read_dataset(spec)
    assert set(before.ts_code) == {"000001.SZ", "600000.SH"}
    assert cli.main([*args, "update", *scope]) == 0
    assert before.equals(store.read_dataset(spec))
    assert cli.main([*args, "validate", "--dataset", spec.name]) == 0
    assert [c["params"]["offset"] for c in wire.calls] == [0, 1, 0, 1]

    service = DataIngestionService(settings, store)

    def other_gaps(names, *_):
        assert set(names).isdisjoint(research_feeds.FEEDS)
        return []

    monkeypatch.setattr(service, "repair_gaps", other_gaps)
    monkeypatch.setattr(service, "_download_dataset", lambda s, *_: DownloadResult(s.name))
    results = service.update(ALL_DATASETS, DAY, refresh_snapshots=True, repair_gaps=True)
    assert {r.dataset for r in results if "explicit research" in r.message and r.skipped} == (
        set(research_feeds.FEEDS) - {"moneyflow_ind_dc"}
    )
    assert not any(r.dataset == "moneyflow_ind_dc" for r in results)
    assert len(wire.calls) == 4


@pytest.mark.parametrize("name", research_feeds.FEEDS)
def test_feed_queries_keep_fields_outside_params(wire: Wire, name: str, request) -> None:
    if name == "moneyflow_ind_dc":
        request.getfixturevalue("legacy_eastmoney")
    feed = research_feeds.FEEDS[name]
    code = "000001.SZ" if feed.code_arg else None
    client = _client()
    day = "20260331" if feed.date_arg == "period" else DAY
    for query in research_feeds._requests(name, day, code):
        wire.replies.append({"code": 0, "data": {"fields": list(feed.columns), "items": []}})
        frame = client.query(name, **query, limit=2, offset=2)
        assert frame.empty and list(frame.columns) == list(feed.columns)
        assert "has_more" not in frame.attrs
        assert wire.calls[-1] == {
            "api_name": name,
            "fields": feed.fields,
            "params": {k: v for k, v in query.items() if k != "fields"} | {"limit": 2, "offset": 2},
        }


@pytest.mark.parametrize("flag", [False, True, 0, 1])
@pytest.mark.parametrize("nested", [False, True])
def test_has_more_survives_client_copy(wire: Wire, flag: bool | int, nested: bool) -> None:
    data = dict(TABLE)
    payload = {"code": 0, "data": data}
    (data if nested else payload)["has_more"] = flag
    wire.replies.append(payload)
    frame = _client().query("stock_st", trade_date=DAY)
    assert frame.attrs["has_more"] is bool(flag)
    assert frame.values.tolist() == TABLE["items"]


def test_feed_consumer_receives_last_full_page(wire: Wire) -> None:
    wire.replies.append(
        {
            "code": 0,
            "msg": None,
            "data": {
                "fields": ["ts_code", "trade_date", "type", "type_name"],
                "items": [["000001.SZ", DAY, "ST", "risk"]],
                "has_more": 0,
            },
        }
    )
    rows = research_feeds.fetch_observations(_client(), "stock_st", DAY, page_size=1)
    assert rows.ts_code.tolist() == ["000001.SZ"]
    assert wire.calls == [
        {
            "api_name": "stock_st",
            "params": {"trade_date": DAY, "limit": 1, "offset": 0},
            "fields": "",
        }
    ]


def test_unsupported_endpoint_or_parameters_never_sent(wire: Wire) -> None:
    api = ResearchTransport(FIXTURE)
    for endpoint in ("daily", "query", "https://example.invalid/"):
        with pytest.raises(AttributeError):
            getattr(api, endpoint)
    for extra in (
        {"url": "https://example.invalid/"},
        {"ts_type_name": "https://example.invalid/"},
        {"token": "override"},
        {"api_name": "daily"},
        {"fields": "ts_code"},
        {"limit": True},
        {"limit": 1001},
        {"offset": -1},
        {"trade_date": "https://example.invalid/"},
    ):
        with pytest.raises(TushareRequestError, match="invalid parameter"):
            api.stock_st(**({"trade_date": DAY} | extra))
    with pytest.raises(TushareParameterError):
        _client(2).query("disclosure_date", ann_date=DAY, fields="ts_code,ann_date")
    with pytest.raises(TushareParameterError):
        _client(2).query("fund_portfolio", period=DAY, ts_code="000001.OF")
    assert not wire.calls


@pytest.mark.parametrize(
    "reply",
    [
        b"invalid JSON",
        b'{"code":-1,"code":0,"data":{"fields":["a"],"items":[]}}',
        b'{"code":0,"data":{"fields":["a"],"items":[],"has_more":1,"has_more":0}}',
        [],
        {"data": TABLE},
        {"code": False, "data": TABLE},
        {"code": 0, "msg": [], "data": TABLE},
        {"code": 0, "data": None},
        *[
            {"code": 0, "data": TABLE | {"fields": fields}}
            for fields in ("ab", [], ["", "a"], ["a", "a"], ["a", 1])
        ],
        *[
            {"code": 0, "data": TABLE | {"items": rows}}
            for rows in (
                None,
                {"a": 1},
                ["ab"],
                [[1]],
                [[1, 2, 3]],
                [[1, [0]]],
                [[1, float("nan")]],
            )
        ],
        *[{"code": 0, "data": TABLE, "has_more": value} for value in (2, 1.0, "0", None)],
        {"code": 0, "data": TABLE | {"has_more": False}, "has_more": 1},
    ],
)
def test_bad_envelope_not_an_empty_page(wire: Wire, reply: object) -> None:
    wire.replies.append(reply)
    with pytest.raises(TushareRequestError):
        ResearchTransport(FIXTURE).stock_st(trade_date=DAY)
    assert len(wire.calls) == 1


@pytest.mark.parametrize(
    ("status", "headers", "reads"),
    [
        (307, {"Location": "https://example.invalid/"}, 0),
        (200, {"Content-Encoding": "gzip"}, 0),
        (200, {"Content-Length": "101"}, 0),
        (200, {}, 1),
    ],
)
def test_rejects_unbounded_bodies_without_draining(
    wire: Wire, monkeypatch: pytest.MonkeyPatch, status: int, headers: dict[str, str], reads: int
) -> None:
    sizes: list[int | None] = []

    class Body(BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            sizes.append(size)
            return super().read(size)

    monkeypatch.setattr(research_transport, "_MAX_BYTES", 100)
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers)
    response.raw = Body(b" " * 200_000)
    wire.replies.append(response)
    with pytest.raises(TushareRequestError):
        ResearchTransport(FIXTURE).stock_st(trade_date=DAY)
    assert response.raw.closed and sizes == [64 * 1024] * reads
    assert len(wire.calls) == 1


def test_truncated_stream_rejected_even_when_json_is_complete(wire: Wire) -> None:
    body = json.dumps({"code": 0, "data": TABLE}).encode()
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Length"] = str(len(body) + 1)
    response.raw = BytesIO(body)
    wire.replies.append(response)
    with pytest.raises(TushareRequestError, match="length"):
        ResearchTransport(FIXTURE).stock_st(trade_date=DAY)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (401, TusharePermissionError),
        (403, TusharePermissionError),
        (400, TushareParameterError),
        ({"code": 40203, "msg": f"permission denied {ECHO}"}, TusharePermissionError),
        ({"code": -1, "msg": f"没有权限 {ECHO}"}, TusharePermissionError),
        ({"code": 40101, "msg": ECHO}, TushareParameterError),
        ({"code": 50101, "msg": f"必填参数 {ECHO}"}, TushareParameterError),
        ({"code": -1, "msg": f"指定数据不存在 {ECHO}"}, TushareNoDataError),
    ],
)
def test_terminal_errors_are_redacted(
    wire: Wire, reply: object, expected: type[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    wire.replies.append(reply)
    client = _client(3)
    with pytest.raises(expected) as caught:
        client.query("stock_st", trade_date=DAY)
    assert len(wire.calls) == client.stats.total == 1 and client.stats.retried == 0
    report = caplog.text + "".join(traceback.format_exception(caught.value))
    assert FIXTURE not in report and "unreviewed" not in report


def test_exhausted_retries_do_not_chain_raw_exceptions(
    wire: Wire, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    wire.replies.extend([requests.Timeout(ECHO), requests.ConnectionError(ECHO)])
    with pytest.raises(TushareRequestError) as caught:
        _client(2).query("stock_st", trade_date=DAY)
    assert len(wire.calls) == 2
    cause = caught.value.__cause__
    assert isinstance(cause, TushareRequestError) and cause.__context__ is None
    assert "tushare request failed; retrying" in caplog.text
    assert "research transport or decoding failure" in caplog.text
    report = caplog.text + "".join(traceback.format_exception(caught.value))
    assert FIXTURE not in report and "unreviewed" not in report
    assert capsys.readouterr() == ("", "")


def test_retry_and_cooldown_belong_to_client(wire: Wire, caplog: pytest.LogCaptureFixture) -> None:
    wire.replies.extend(
        [
            requests.Timeout(ECHO),
            502,
            {"code": 40203, "msg": ECHO},
            429,
            {"code": 40203, "msg": f"频率超限(100次/分钟) {ECHO}"},
            {"code": 0, "data": TABLE},
        ]
    )
    client = _client(6)
    assert len(client.query("stock_st", trade_date=DAY)) == 1
    assert len(wire.calls) == client.stats.total == 6
    assert client.stats.rate_limit_errors == 2 and client.stats.retried == 5
    assert wire.delays.count(60.0) == 2
    assert client._endpoint_rate_limiters["stock_st"]._min_interval == pytest.approx(60 / 90)
    assert FIXTURE not in caplog.text and "unreviewed" not in caplog.text


@pytest.mark.parametrize("fault", ["none", "page", "table", "missing", "directory"])
def test_board_gap_review_is_offline_and_never_patches_history(tmp_path, monkeypatch, wire, fault):
    import pandas as pd
    from scripts.data_checks import board_gap_review as review

    from ashare_quant.data.storage import ParquetDataStore

    cfg = AppSettings(tushare_token=SecretStr(FIXTURE))
    cfg.paths.runs = tmp_path / "runs"
    cfg.paths.parquet_store = tmp_path / "raw"
    monkeypatch.setattr(cli, "load_settings", lambda _: cfg)
    store = ParquetDataStore(cfg.paths.parquet_store)
    store.write(
        get_dataset_spec("trade_cal"), pd.DataFrame([dict(exchange="SSE", cal_date=DAY, is_open=1)])
    )
    root = tmp_path / "history"
    output = tmp_path / "reports"
    rows = [
        [f"885{i:03}.TI", DAY, i, "概念板块", f"2026-01-27 {hour}:00:00"]
        for hour in (18, 21)
        for i in range(1, 21)
    ]
    wire.replies.extend(
        [
            _board_reply("exchange cal_date is_open", [["SSE", DAY, 1]]),
            _board_reply(
                "ts_code trade_date name count",
                [
                    ["800001.TS", DAY, "A", 1],
                    ["800002.TS", DAY, "B", 1],
                ],
            ),
            _board_reply("ts_code trade_date close", [["800001.TS", DAY, 15.2]]),
            _board_reply("ts_code trade_date rank data_type rank_time", rows),
        ]
    )
    args = [
        "data",
        "--storage-root",
        str(root),
        "board-backfill",
        "--dataset",
        "ts_daily",
        "--dataset",
        "ths_hot",
        "--start-date",
        DAY,
        "--end-date",
        DAY,
        "--quarantine-quote-gaps",
        "--quarantine-ranking-gaps",
    ]
    assert cli.main([*args, "--execute"]) == 4
    wire.calls.clear()
    if fault == "missing":
        (root / "_quarantine" / "ths_hot" / DAY).rename(tmp_path / "missing")
        with pytest.raises(DataValidationError, match="missing checkpoint"):
            review.freeze(cfg, root, output, DAY, DAY)
        assert not output.exists()
        return
    path = review.freeze(cfg, root, output, DAY, DAY)
    assert review.freeze(cfg, root, output, DAY, DAY) == path
    assert cli.main(args) == 4
    assert not (root / "ts_daily").exists() and not (root / "ths_hot").exists()
    assert not wire.calls
    root.rename(tmp_path / "detached")
    summary = review.verify(path)
    assert summary["source_status"] == "INCOMPLETE"
    assert summary["model_authorized"] is False
    assert summary["eligible_sections"] == 0
    assert summary["missing_codes"] == {"800002.TS": 1}
    prices = pd.read_parquet(path / "quote_observations.parquet")
    assert prices.ts_code.tolist() == ["800001.TS"]
    missing = pd.read_parquet(path / "missing_quotes.parquet")
    assert missing.ts_code.tolist() == ["800002.TS"] and "close" not in missing
    ranks = pd.read_parquet(path / "ranking_observations.parquet")
    assert ranks.ts_code.nunique() == 20 and len(ranks) == 40
    assert ranks.time_exclusion.value_counts().to_dict() == {
        "AFTER_CUTOFF": 20,
        "AVAILABILITY_UNVERIFIED": 20,
    }
    if fault == "none":
        return
    if fault == "table":
        target = path / "ranking_observations.parquet"
        ranks.loc[0, "rank"] = 3
        ranks.to_parquet(target, index=False)
    elif fault == "directory":
        target = next((path / "sources").rglob("slice.parquet"))
        target.write_bytes(target.read_bytes() + b"x")
    else:
        target = next((path / "sources").rglob("page-000.json"))
        target.write_bytes(target.read_bytes() + b" ")
    marker = path / "manifest.json"
    meta = json.loads(marker.read_bytes())
    meta["artifact_hashes"][str(target.relative_to(path))] = hashlib.sha256(
        target.read_bytes()
    ).hexdigest()
    marker.write_text(json.dumps(meta))
    with pytest.raises(DataValidationError):
        review.verify(path)


def _board_reply(fields, rows, more=False):
    data = {"items": rows, "fields": fields.split(), "has_more": more}
    return json.dumps({"code": 0, "data": data}, indent=1).encode()


@pytest.fixture
def ranking_settings(monkeypatch):
    class ReceiptClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 27, 19, 20, tzinfo=tz)

    monkeypatch.setattr(board_rankings, "datetime", ReceiptClock)
    settings = AppSettings(tushare_token=SecretStr(FIXTURE))
    settings.data.retry_attempts = 1
    return settings


@pytest.mark.parametrize(
    "destination", ["store", "store/ths_hot", ".", "raw", "processed", "models", "runs", "paper"]
)
def test_ranking_capture_requires_isolated_output_before_request(
    tmp_path, wire, ranking_settings, destination
):
    ranking_settings.paths.parquet_store = tmp_path / "store"
    ranking_settings.paths.raw_data = tmp_path / "raw"
    ranking_settings.paths.processed_data = tmp_path / "processed"
    ranking_settings.paths.models = tmp_path / "models"
    ranking_settings.paths.runs = tmp_path / "runs"
    ranking_settings.paths.paper_trading = tmp_path / "paper"
    with pytest.raises(DataValidationError, match="isolated"):
        board_rankings.capture_ranking(
            ranking_settings,
            tmp_path / destination,
            "ths_hot",
            DAY,
            get_dataset_spec("ths_hot").params["market"],
            allow_network=True,
        )
    assert not wire.calls
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["none", "tamper", "unfinished", "identity"])
@pytest.mark.parametrize("dataset", ["ths_hot", "dc_hot"])
def test_research_rankings_preserve_all_select_one_time(
    tmp_path, wire, ranking_settings, problem, dataset, request
):
    if dataset == "dc_hot":
        restore = request.getfixturevalue("legacy_eastmoney")
    market = get_dataset_spec(dataset).params["market"]
    kind = "人气榜" if dataset == "dc_hot" else market
    time = "2026-01-27 "
    rows = [
        [code, DAY, rank, market, time + clock]
        for clock, codes in [
            ("10:00:00", ["000001.SZ", "000002.SZ"]),
            ("18:00:00", ["000002.SZ", "000003.SZ"]),
            ("19:00:00", ["000001.SZ", "000001.SZ"]),
            ("19:01:00", ["000004.SZ"]),
            ("20:00:00", ["000002.SZ", "000001.SZ"]),
        ]
        for rank, code in enumerate(codes, 1)
    ]
    if dataset == "ths_hot":
        for row in rows:
            row[0] = "885" + row[0][3:6] + ".TI"
    if problem == "identity":
        rows[0][1] = "20260202"
    raw = _board_reply("ts_code trade_date rank data_type rank_time", rows, problem == "unfinished")
    wire.replies.append(raw)
    with pytest.raises(DataValidationError, match="opt-in"):
        board_rankings.capture_ranking(ranking_settings, tmp_path, dataset, DAY, kind)
    assert not wire.calls
    if problem in {"unfinished", "identity"}:
        if problem == "unfinished":
            wire.replies.append(_board_reply("ts_code trade_date rank data_type rank_time", []))
        with pytest.raises(DataValidationError):
            board_rankings.capture_ranking(
                ranking_settings, tmp_path, dataset, DAY, kind, allow_network=True
            )
        assert not list(tmp_path.iterdir())
        return
    path = board_rankings.capture_ranking(
        ranking_settings, tmp_path, dataset, DAY, kind, allow_network=True
    )
    assert wire.calls[0]["params"]["is_new"] == "N"
    assert wire.calls[0]["params"].get("hot_type") == (kind if dataset == "dc_hot" else None)
    assert (path / "page-000.json").read_bytes() == raw
    cutoff = datetime.fromisoformat("2026-01-27T19:30:00+08:00")
    if problem == "tamper":
        (path / "page-000.json").write_bytes(raw + b" ")
        with pytest.raises(DataValidationError, match="damaged"):
            board_rankings.research_section(path, path.name, cutoff=cutoff, depth=2)
        return
    view = board_rankings.research_section(path, path.name, cutoff=cutoff, depth=2)
    assert view.section.ts_code.tolist() == [rows[2][0], rows[3][0]]
    assert view.identity["selected_rank_time"] == time + "18:00:00"
    assert not view.identity["model_authorized"]
    assert view.observations["rank"].tolist() == [r[2] for r in rows]
    assert view.observations.quality_exclusion.value_counts().to_dict() == {
        "CONFLICT": 2,
        "RANK_COVERAGE": 1,
    }
    assert view.observations.time_exclusion.eq("AFTER_CUTOFF").sum() == 2
    assert board_rankings.research_section(
        path, path.name, cutoff=cutoff.replace(minute=15), depth=2
    ).section.empty
    with pytest.raises(DataValidationError, match="manifest"):
        board_rankings.research_section(path, "0" * 64, cutoff=cutoff, depth=2)
    assert len(wire.calls) == 1
    if dataset == "dc_hot":
        restore()
        with pytest.raises(DataValidationError, match="dc_hot"):
            board_rankings.research_section(path, path.name, cutoff=cutoff, depth=2)


@pytest.fixture
def quote_segment(tmp_path, monkeypatch, wire, legacy_eastmoney):
    cfg = AppSettings(tushare_token=SecretStr(FIXTURE))
    cfg.paths.runs = tmp_path / "runs"
    cfg.data.tushare_page_size = 2
    cfg.data.retry_attempts = 1
    monkeypatch.setattr(cli, "load_settings", lambda _: cfg)
    root = tmp_path / "isolated"
    dates = [DAY, "20260128"]
    codes = ["BK1001.DC", "BK1002.DC", "BK1003.DC"]
    wire.replies.append(_board_reply("exchange cal_date is_open", [["SSE", d, 1] for d in dates]))
    for d in dates:
        directory = [[code, d, "name", "概念板块"] for code in codes]
        for rows in [directory[:2], directory[2:]]:
            wire.replies.append(_board_reply("ts_code trade_date name idx_type", rows))
    for d in dates:
        prices = [[code, d, 12.34] for code in codes]
        for rows in [prices[:2], [] if d == DAY else prices[2:]]:
            wire.replies.append(_board_reply("ts_code trade_date close", rows))
    args = [
        "data",
        "--storage-root",
        str(root),
        "board-backfill",
        "--dataset",
        "dc_daily",
        "--start-date",
        DAY,
        "--end-date",
        dates[1],
        "--quarantine-quote-gaps",
    ]
    return root, args


def test_quote_gap_partial_replay_and_later_explicit_recovery(quote_segment, wire, capsys):
    root, args = quote_segment
    original = wire.replies[5:7]
    assert cli.main([*args, "--execute"]) == 4
    report = json.loads(capsys.readouterr().out)
    assert report["segment_validation"] == "PARTIAL"
    assert report["datasets"]["dc_daily"] == {"sessions": 1, "rows": 3, "fetched": 1}
    (gap,) = report["quarantined"]
    assert gap["missing_codes"] == ["BK1003.DC"] and gap["trade_date"] == DAY
    folder = root / "_quarantine" / "dc_daily" / DAY / gap["capture_id"]
    assert [p.read_bytes() for p in sorted(folder.glob("page*.json"))] == original
    assert FIXTURE not in (folder / "manifest.json").read_text()
    assert not (root / ".board-checkpoints" / "dc_daily" / DAY).exists()
    assert not wire.replies
    wire.calls.clear()
    assert cli.main(args) == 4
    assert cli.main([*args, "--execute"]) == 4
    assert cli.main(args[:-1]) == 2
    assert cli.main([*args[:3], "gaps", *args[4:-1]]) == 1
    assert not wire.calls
    wire.replies.extend(
        [original[0], _board_reply("ts_code trade_date close", [["BK1003.DC", DAY, 9]])]
    )
    assert cli.main([*args[:-1], "--execute"]) == 0
    assert cli.main(args) == 0
    assert len(wire.calls) == 2
    assert [p.read_bytes() for p in sorted(folder.glob("page*.json"))] == original


def test_quote_gap_all_days_quarantined_never_creates_a_partition(quote_segment, wire, capsys):
    root, args = quote_segment
    wire.replies[-1] = _board_reply("ts_code trade_date close", [])
    assert cli.main([*args, "--execute"]) == 4
    report = json.loads(capsys.readouterr().out)
    assert len(report["quarantined"]) == 2
    assert report["datasets"]["dc_daily"]["sessions"] == 0
    assert not (root / "dc_daily").exists()
    assert not (root / ".board-checkpoints" / "dc_daily").exists()
    wire.calls.clear()
    assert cli.main(args) == 4
    assert not wire.calls


@pytest.mark.parametrize("case", ["superset", "mixed", "disjoint"])
def test_explicit_dc_directory_conflict_preserves_both_differences(
    quote_segment, wire, capsys, case
):
    root, args = quote_segment
    fields = "ts_code trade_date close"
    if case == "disjoint":
        wire.replies[5] = _board_reply(fields, [["BK9999.DC", DAY, 12]])
    elif case == "mixed":
        wire.replies[6] = _board_reply(fields, [["BK9999.DC", DAY, 12]])
    else:
        wire.replies[6:7] = [
            _board_reply(fields, [["BK1003.DC", DAY, 4], ["BK9999.DC", DAY, 12]]),
            _board_reply(fields, []),
        ]
    args.append("--quarantine-directory-conflicts")
    if case == "disjoint":
        assert cli.main([*args, "--execute"]) == 2
        assert not (root / "_quarantine").exists()
        return
    assert cli.main([*args, "--execute"]) == 4
    receipt = json.loads(capsys.readouterr().out)
    (gap,) = receipt["quarantined"]
    assert gap["extra_codes"] == ["BK9999.DC"]
    assert gap["missing_codes"] == (["BK1003.DC"] if case == "mixed" else [])
    assert gap["contract"] == "board_directory_conflict_v1"
    assert receipt["datasets"]["dc_daily"]["sessions"] == 1
    assert not (root / ".board-checkpoints" / "dc_daily" / DAY).exists()
    wire.calls.clear()
    assert cli.main(args) == 4
    assert cli.main(args[:-1]) == 2
    assert not wire.calls


@pytest.mark.parametrize("missing", ["人气榜", "飙升榜"])
def test_partial_ranking_capture_and_replay(quote_segment, wire, capsys, missing):
    root, args = quote_segment
    args[5] = "dc_hot"
    args[-1] = "--quarantine-ranking-gaps"
    fields = "ts_code trade_date rank data_type"
    bodies = [
        _board_reply(fields, [] if d == DAY and kind == missing else [["000001.SZ", d, 1, kind]])
        for d in (DAY, "20260128")
        for kind in ("人气榜", "飙升榜")
    ]
    wire.replies[1:] = bodies
    assert cli.main([*args, "--execute"]) == 4
    receipt = json.loads(capsys.readouterr().out)
    (gap,) = receipt["quarantined"]
    assert gap["missing_rankings"] == [missing] and gap["received"] == 1
    assert receipt["datasets"]["dc_hot"] == {"sessions": 1, "rows": 2, "fetched": 1}
    assert not (root / ".board-checkpoints" / "dc_hot" / DAY).exists()
    folder = root / "_quarantine" / "dc_hot" / DAY / gap["capture_id"]
    assert [p.read_bytes() for p in sorted(folder.glob("page*.json"))] == bodies[:2]
    wire.calls.clear()
    assert cli.main(args) == 4
    assert cli.main([*args, "--execute"]) == 4
    assert cli.main(args[:-1]) == 2
    assert not wire.calls
    marker = folder / "manifest.json"
    record = json.loads(marker.read_bytes())
    record["pages"][1]["params"]["hot_type"] = "人气榜"
    marker.write_text(json.dumps(record))
    folder.rename(folder.with_name(hashlib.sha256(marker.read_bytes()).hexdigest()))
    assert cli.main([*args, "--execute"]) == 2
    assert not wire.calls


@pytest.mark.parametrize("duplicated", ["人气榜", "飙升榜"])
def test_dc_multitime_rankings_record_only_attempted_queries(
    quote_segment, wire, capsys, duplicated
):
    root, args = quote_segment
    cli.load_settings("config/default.yaml").data.tushare_page_size = 3
    args[5] = "dc_hot"
    args[-1] = "--quarantine-ranking-gaps"
    fields = "ts_code trade_date rank data_type rank_time"
    kinds = ["人气榜", "飙升榜"]
    raw = []
    for kind in kinds:
        rows = [["000001.SZ", DAY, 1, kind, "21:00"]]
        if kind == duplicated:
            rows.append(["000001.SZ", DAY, 2, kind, "22:00"])
        raw.append(_board_reply(fields, rows))
        if kind == duplicated:
            break
    wire.replies[1:] = [
        *raw,
        *[_board_reply(fields, [["000001.SZ", "20260128", 1, k, "21:00"]]) for k in kinds],
    ]
    assert cli.main([*args, "--execute"]) == 4
    receipt = json.loads(capsys.readouterr().out)
    (gap,) = receipt["quarantined"]
    assert gap["ranking"] == duplicated and gap["duplicate_codes"] == ["000001.SZ"]
    assert gap["not_requested_rankings"] == kinds[len(raw) :]
    assert receipt["datasets"]["dc_hot"]["sessions"] == 1
    assert not (root / ".board-checkpoints" / "dc_hot" / DAY).exists()
    folder = root / "_quarantine" / "dc_hot" / DAY / gap["capture_id"]
    assert [p.read_bytes() for p in sorted(folder.glob("page*.json"))] == raw
    studies = board_rankings.historical_rankings(
        root, "dc_hot", DAY, cutoff=datetime.fromisoformat("2026-01-27T23:00:00+08:00"), depth=1
    )
    assert all(s.section.empty for s in studies)
    assert len(studies[kinds.index(duplicated)].observations) == 2
    assert (studies[1].identity["status"] == "NOT_REQUESTED") == (duplicated == kinds[0])
    wire.calls.clear()
    assert cli.main(args) == 4 and not wire.calls


@pytest.fixture
def empty_rankings(quote_segment, wire):
    root, args = quote_segment
    args[5] = "dc_hot"
    args[-1] = "--quarantine-ranking-gaps"
    fields = "ts_code trade_date rank data_type rank_time"
    bodies = []
    for i in range(2):
        response = json.loads(_board_reply(fields, []))
        response["request_id"] = f"request-{i}"
        response["data"]["count"] = 0
        bodies.append(json.dumps(response, indent=2).encode())
    wire.replies[1:] = bodies + [
        _board_reply(fields, [["000001.SZ", "20260128", 1, kind, "22:00"]])
        for kind in ("人气榜", "飙升榜")
    ]
    return root, args, bodies


def test_double_empty_ranking_quarantine_and_offline_resume(
    empty_rankings, wire, capsys, legacy_eastmoney
):
    root, args, bodies = empty_rankings
    assert cli.main([*args, "--execute"]) == 4
    receipt = json.loads(capsys.readouterr().out)
    (gap,) = receipt["quarantined"]
    assert receipt["segment_validation"] == "PARTIAL"
    assert gap["contract"] == "board_ranking_empty_v1"
    assert gap["status"] == "INCOMPLETE"
    assert (gap["expected"], gap["received"], gap["observed_rows"]) == (2, 0, 0)
    assert gap["missing_rankings"] == ["人气榜", "飙升榜"]
    assert receipt["datasets"]["dc_hot"] == {"sessions": 1, "rows": 2, "fetched": 1}
    folder = root / "_quarantine" / "dc_hot" / DAY / gap["capture_id"]
    assert [p.read_bytes() for p in sorted(folder.glob("page*.json"))] == bodies
    assert not (root / ".board-checkpoints" / "dc_hot" / DAY).exists()
    wire.calls.clear()
    assert cli.main(args) == 4
    assert cli.main([*args, "--execute"]) == 4
    legacy_eastmoney()
    assert cli.main(args) == 4
    assert cli.main([*args, "--execute"]) == 2
    assert cli.main([*args[:3], "gaps", *args[4:-1]]) == 1
    assert cli.main(args[:-1]) == 2
    assert not wire.calls


@pytest.mark.parametrize(
    "fault", ["strict", "http", "fields", "count", "more", "unknown", "repeated", "no_id"]
)
def test_double_empty_requires_distinct_complete_responses(empty_rankings, wire, fault):
    root, args, bodies = empty_rankings
    response = json.loads(bodies[1])
    if fault == "strict":
        args.pop()
    elif fault == "fields":
        response["data"]["fields"].append("changed")
    elif fault == "count":
        response["data"]["count"] = 1
    elif fault == "more":
        response["data"]["has_more"] = True
    elif fault == "unknown":
        del response["data"]["has_more"]
    elif fault == "repeated":
        response["request_id"] = "request-0"
    elif fault == "no_id":
        del response["request_id"]
    wire.replies[2] = 403 if fault == "http" else response
    assert cli.main([*args, "--execute"]) == 2
    assert not (root / "_quarantine").exists()
    assert not (root / "dc_hot").exists()


@pytest.mark.parametrize("fault", ["raw", "missing", "count", "offset", "kind", "date", "status"])
def test_double_empty_replay_checks_bytes_and_business_identity(empty_rankings, wire, fault):
    root, args, _ = empty_rankings
    assert cli.main([*args, "--execute"]) == 4
    wire.calls.clear()
    (folder,) = (root / "_quarantine" / "dc_hot" / DAY).iterdir()
    marker = folder / "manifest.json"
    record = json.loads(marker.read_bytes())
    page = folder / "page-001.json"
    if fault == "raw":
        page.write_bytes(page.read_bytes() + b" ")
    elif fault == "missing":
        page.unlink()
        record["pages"].pop()
    elif fault == "count":
        response = json.loads(page.read_bytes())
        response["data"]["count"] = 8
        page.write_text(json.dumps(response))
        record["pages"][1]["sha256"] = hashlib.sha256(page.read_bytes()).hexdigest()
    elif fault == "status":
        record["status"] = "COMPLETE"
    else:
        record["pages"][1]["params"].update(
            {
                "offset": {"offset": 2},
                "kind": {"hot_type": "人气榜"},
                "date": {"trade_date": "20260128"},
            }[fault]
        )
    marker.write_text(json.dumps(record))
    folder.rename(folder.with_name(hashlib.sha256(marker.read_bytes()).hexdigest()))
    assert cli.main([*args, "--execute"]) == 2
    assert not wire.calls


@pytest.mark.parametrize("fault", ["http", "empty", "schema", "wrong", "pagination", "strict"])
def test_rankings_quarantine_is_not_an_error_bypass(quote_segment, wire, fault):
    root, args = quote_segment
    args[5] = "dc_hot"
    if fault != "strict":
        args[-1] = "--quarantine-ranking-gaps"
    fields = "ts_code trade_date rank data_type"
    kind = "飙升榜" if fault == "wrong" else "人气榜"
    wire.replies[1:] = [
        _board_reply(fields, [] if fault == "empty" else [["000001.SZ", DAY, 1, kind]]),
        403
        if fault == "http"
        else _board_reply(
            "ts_code trade_date" if fault == "schema" else fields, [], fault == "pagination"
        ),
    ]
    assert cli.main([*args, "--execute"]) == 2
    assert not (root / "_quarantine").exists()
    assert not (root / "dc_hot").exists()


@pytest.mark.parametrize("case", ["duplicate", "overlap", "full", "bad_rank", "strict"])
def test_only_terminal_single_page_ths_duplicates_are_isolated(quote_segment, wire, capsys, case):
    root, args = quote_segment
    args[5] = "ths_hot"
    args[-1] = "--quarantine-ranking-gaps"
    if case == "strict":
        args.pop()
    if case not in {"overlap", "full"}:
        cli.load_settings("config/default.yaml").data.tushare_page_size = 3
    fields = "ts_code trade_date rank data_type"
    one = ["885001.TI", DAY, 1, "概念板块"]
    other = ["885001.TI", DAY, 0 if case == "bad_rank" else 2, "概念板块"]
    if case == "overlap":
        pages = [
            _board_reply(fields, [one, ["885002.TI", DAY, 2, "概念板块"]]),
            _board_reply(fields, [other]),
        ]
    else:
        pages = [_board_reply(fields, [one, other])]
    wire.replies[1:] = [*pages, _board_reply(fields, [["885001.TI", "20260128", 1, "概念板块"]])]
    if case != "duplicate":
        assert cli.main([*args, "--execute"]) == 2
        assert not (root / "_quarantine").exists()
        return
    assert cli.main([*args, "--execute"]) == 4
    receipt = json.loads(capsys.readouterr().out)
    (gap,) = receipt["quarantined"]
    assert gap["duplicate_codes"] == ["885001.TI"]
    assert gap["observed_rows"] == 2 and gap["distinct_codes"] == 1
    assert receipt["datasets"]["ths_hot"] == {"sessions": 1, "rows": 1, "fetched": 1}
    assert not (root / ".board-checkpoints" / "ths_hot" / DAY).exists()
    folder = root / "_quarantine" / "ths_hot" / DAY / gap["capture_id"]
    assert (folder / "page-000.json").read_bytes() == pages[0]
    wire.calls.clear()
    assert cli.main(args) == 4
    assert cli.main([*args, "--execute"]) == 4
    assert not wire.calls


@pytest.mark.parametrize("fault", ["extra", "duplicate", "empty", "partial", "credential", "http"])
def test_quote_quarantine_does_not_bypass_hard_errors(quote_segment, wire, fault):
    root, args = quote_segment
    rows = [["BK1001.DC", DAY, 1], ["BK1002.DC", DAY, 2]]
    if fault == "extra":
        rows[0][0] = "BK9999.DC"
    if fault == "duplicate":
        rows[0] = rows[1]
    if fault == "empty":
        rows.clear()
    if fault == "partial":
        rows.pop()
    wire.replies[5] = _board_reply("ts_code trade_date close", rows, fault == "partial")
    if fault == "credential":
        wire.replies[5] = {"code": 0, "msg": ECHO, "data": json.loads(wire.replies[5])["data"]}
    if fault == "http":
        wire.replies[5] = 403
    assert cli.main([*args, "--execute"]) == 2
    assert not (root / "_quarantine").exists()
    assert not (root / "dc_daily").exists()


@pytest.mark.parametrize(
    "fault", ["missing", "raw", "rehashed", "offset", "missing-terminal", "redirect"]
)
def test_quote_quarantine_rebuilt_before_reuse(tmp_path, quote_segment, wire, fault):
    root, args = quote_segment
    target = root / "_quarantine" / "dc_daily" / DAY
    if fault == "redirect":
        target.parent.mkdir(parents=True)
        target.symlink_to(tmp_path)
    else:
        assert cli.main([*args, "--execute"]) == 4
        wire.calls.clear()
        (folder,) = target.iterdir()
        page = sorted(folder.glob("page*.json"))[0]
        if fault == "missing":
            page.unlink()
        elif fault == "raw":
            page.write_bytes(b"corrupt")
        else:
            marker = folder / "manifest.json"
            record = json.loads(marker.read_bytes())
            if fault == "missing-terminal":
                record["pages"].pop()
                (folder / "page-001.json").unlink()
            elif fault == "offset":
                record["pages"][1]["params"]["offset"] = 0
            else:
                record["missing_codes"] = ["BK9999.DC"]
            marker.write_text(json.dumps(record))
            folder.rename(target / hashlib.sha256(marker.read_bytes()).hexdigest())
    assert cli.main([*args, "--execute"]) == 2
    assert not wire.calls
