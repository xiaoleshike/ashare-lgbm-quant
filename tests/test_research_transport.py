"""Exercise the real client and Requests preparation with an offline HTTP adapter."""

from __future__ import annotations

import json
import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from pydantic import SecretStr

from ashare_quant import cli
from ashare_quant.config import AppSettings
from ashare_quant.data import research_feeds, research_transport, tushare_client
from ashare_quant.data.datasets import ALL_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import (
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
    assert {r.dataset for r in results if "explicit research" in r.message and r.skipped} == set(
        research_feeds.FEEDS
    )
    assert len(wire.calls) == 4


@pytest.mark.parametrize("name", research_feeds.FEEDS)
def test_feed_queries_keep_fields_outside_params(wire: Wire, name: str) -> None:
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
