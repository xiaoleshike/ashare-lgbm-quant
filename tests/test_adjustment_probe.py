from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import SecretStr

from ashare_quant.config.settings import AppSettings, DataSettings, PathSettings
from ashare_quant.data import tushare_client
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features import adjustment_probe as probe

DAY = "20261218"
FIELDS = ["ts_code", "trade_date", "adj_factor"]


def _response(day=DAY, **overrides):
    data = dict(
        fields=FIELDS,
        items=[["000001.SZ", day, 1.01], ["830001.BJ", day, 2], ["600519.SH", day, 1.2]],
        count=0,
        has_more=False,
    )
    return {"code": 0, "data": {**data, **overrides}}


@pytest.fixture
def transport(tmp_path, monkeypatch):
    settings = AppSettings(
        paths=PathSettings(parquet_store=tmp_path / "raw"),
        data=DataSettings(retry_attempts=1, rate_limit_per_minute=120),
        tushare_token=SecretStr("test-fixture"),
    )
    state = SimpleNamespace(
        settings=settings, responses=[], requests=[], connections=[], delays=[], closed=0
    )

    class Connection:
        def __init__(self, host, timeout):
            state.connections.append((host, timeout))

        def request(self, method, path, body, headers):
            payload = json.loads(body)
            payload.pop("token")
            state.requests.append((method, path, headers, payload))

        def getresponse(self):
            reply = state.responses.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if isinstance(reply, int):
                return SimpleNamespace(status=reply)
            body = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
            return SimpleNamespace(status=200, read=lambda: body)

        def close(self):
            state.closed += 1

    monkeypatch.setattr(probe, "HTTPSConnection", Connection)
    monkeypatch.setattr(
        tushare_client, "time", SimpleNamespace(monotonic=lambda: 100, sleep=state.delays.append)
    )
    yield state
    assert not settings.paths.parquet_store.exists()
    assert state.closed == len(state.connections)


def test_read_only_market_query_preserves_source_codes_and_limits(transport):
    days = ("20261217", DAY)
    transport.responses.extend(_response(day, count=3) for day in days)
    result = probe.probe_adjustments(transport.settings, days)
    expected = pd.DataFrame(
        [row for d in days for row in _response(d)["data"]["items"]], columns=FIELDS
    )
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    assert transport.connections == [("api.waditu.com", 30)] * 2
    assert transport.delays == [0.5]
    for (method, path, headers, payload), day in zip(transport.requests, days, strict=True):
        assert (method, path) == ("POST", "/dataapi/adj_factor")
        assert headers == {"Content-Type": "application/json"}
        assert payload == {
            "api_name": "adj_factor",
            "fields": ",".join(FIELDS),
            "params": {"trade_date": day, "ts_type_name": "https://api.waditu.com/dataapi"},
        }


@pytest.mark.parametrize("dates", [(), (DAY, DAY), (DAY, "20260229"), ("2026-12-18",)])
def test_invalid_dates_rejected_before_first_request(transport, dates):
    with pytest.raises(DataValidationError, match="anchor dates"):
        probe.probe_adjustments(transport.settings, dates)
    assert not transport.connections


@pytest.mark.parametrize(
    "bad",
    [
        301,
        307,
        308,
        401,
        502,
        b"malformed",
        {"code": 0},
        {"code": False, "data": _response()["data"]},
        _response(has_more=True),
        _response(count=4),
        _response(fields=["ts_code", "trade_date", "close"]),
        _response(items=[]),
        _response(items=[["000001.SZ", DAY, 1], ["000001.SZ", DAY, 2]]),
        _response(items=[["000001.SZ", DAY]]),
        _response(items=[["000001.SZ", "20261217", 1]]),
        _response(items=[["000001.SZ", None, 1]]),
        _response(items=[["ABC123.SZ", DAY, 1]]),
        _response(items=[[None, DAY, 1]]),
        *[
            _response(items=[["000001.SZ", DAY, factor]])
            for factor in [True, "1", None, 0, -1, float("inf"), float("nan")]
        ],
    ],
)
def test_bad_response_rejects_entire_probe(transport, bad):
    transport.responses.extend([_response("20261217"), bad])
    with pytest.raises(DataValidationError, match="anchor probe failed"):
        probe.probe_adjustments(transport.settings, ("20261217", DAY))
    assert len(transport.requests) == 2


def test_probe_respects_retry_without_exposing_provider_errors(transport, caplog):
    transport.settings.data.retry_attempts = 3
    transport.responses.extend(
        [
            OSError("private provider content"),
            {"code": -1, "msg": "private provider content 频率超限(100次/分钟)"},
            _response(),
        ]
    )
    assert len(probe.probe_adjustments(transport.settings, (DAY,))) == 3
    assert len(transport.requests) == 3
    assert 60.0 in transport.delays
    assert "private provider content" not in caplog.text
    assert "test-fixture" not in caplog.text


def test_permission_failure_is_terminal_and_redacted(transport, caplog):
    transport.settings.data.retry_attempts = 3
    transport.responses.append({"code": -1, "msg": "permission denied: private provider content"})
    with pytest.raises(DataValidationError) as exc:
        probe.probe_adjustments(transport.settings, (DAY,))
    assert len(transport.requests) == 1
    assert "private provider content" not in str(exc.value) + caplog.text
    assert "test-fixture" not in caplog.text


def test_missing_configuration_fails_without_network(transport):
    transport.settings.tushare_token = None
    with pytest.raises(DataValidationError, match="anchor probe failed"):
        probe.probe_adjustments(transport.settings, (DAY,))
    assert not transport.connections
