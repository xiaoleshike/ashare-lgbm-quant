"""No network, user key, credential store or remote account needed."""

import io
import json
import traceback
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from ashare_quant.research.screening import transport
from ashare_quant.research.screening.transport import Reply, ScreenError, send


def _request() -> dict:
    return {
        "model": "gpt-6.3-astra",
        "service_tier": "default",
        "store": False,
        "max_output_tokens": 100,
        "input": "synthetic-input",
        "instructions": "只返回结构化数据",
        "text": {"format": {"type": "json_schema", "strict": True, "name": "test", "schema": {}}},
        "reasoning": {"effort": "medium"},
    }


def _response() -> dict:
    return {
        "id": "resp_test",
        "model": "gpt-6.3-astra",
        "status": "completed",
        "service_tier": "default",
        "max_output_tokens": 100,
        "usage": {
            "input_tokens": 25,
            "output_tokens": 7,
            "total_tokens": 32,
            "input_tokens_details": {
                "cached_tokens": 3,
                "cache_write_tokens": 2,
                "cache_write_tokens_details": {"ttl_30m_tokens": 2, "ttl_12h_tokens": 0},
            },
            "output_tokens_details": {"reasoning_tokens": 1},
        },
        "output": [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": '{"ok":true}'}],
            },
        ],
    }


@pytest.fixture
def wire(tmp_path, monkeypatch):
    factory = Mock()
    monkeypatch.setattr(transport.http.client, "HTTPSConnection", factory)
    key = tmp_path / ".gpt_apikey"
    key.write_text("synthetic-secret\n")
    key.chmod(0o600)

    def receive(data, status=200, headers=None):
        response = factory.return_value.getresponse.return_value
        response.status = status
        response.getheader.side_effect = (headers or {}).get
        payload = data if isinstance(data, bytes) else json.dumps(data).encode()
        response.read1.side_effect = io.BytesIO(payload).read1
        return factory

    return receive


def _failure(tmp_path, code, body=None) -> ScreenError:
    with pytest.raises(ScreenError) as caught:
        send(tmp_path, body or _request(), 10)
    error = caught.value
    assert error.code == code
    assert error.__context__ is None and error.__cause__ is None
    diagnostic = "".join(traceback.format_exception(error))
    assert all(
        word not in diagnostic for word in ("synthetic-input", "synthetic-secret", "raw-error")
    )
    return error


def test_one_direct_request_and_filtered_reply(tmp_path, wire) -> None:
    factory = wire(_response())
    reply = send(tmp_path, _request(), 10)
    factory.assert_called_once_with("api.openai.com", timeout=10)
    con = factory.return_value
    con.request.assert_called_once()
    args, kwargs = con.request.call_args
    assert args == ("POST", "/v1/responses")
    assert kwargs["headers"]["Authorization"] == "Bearer synthetic-secret"
    assert json.loads(kwargs["body"]) == _request()
    con.close.assert_called_once()
    assert reply.model_dump() == dict(
        response_id="resp_test",
        model="gpt-6.3-astra",
        input_tokens=25,
        output_tokens=7,
        cached_tokens=3,
        cache_write_tokens=2,
        data={"ok": True},
    )
    with pytest.raises(ValidationError):
        reply.output_tokens = 10
    for update in ({"other": "extra"}, {"input_tokens": "3"}):
        with pytest.raises(ValidationError):
            Reply.model_validate({**reply.model_dump(), **update})


@pytest.mark.parametrize(
    ("patch", "code"),
    [
        ({"model": "wrong"}, "MODEL"),
        ({"store": True}, "INVALID_REQUEST"),
        ({"service_tier": "priority"}, "INVALID_REQUEST"),
        ({"tools": ["web_search"]}, "INVALID_REQUEST"),
        ({"max_output_tokens": True}, "INVALID_REQUEST"),
        ({"input": float("nan")}, "INVALID_REQUEST"),
    ],
)
def test_invalid_request_precedes_key_and_connection(tmp_path, wire, monkeypatch, patch, code):
    read = Mock()
    monkeypatch.setattr(transport.credentials, "read_api_key", read)
    factory = wire(_response())
    _failure(tmp_path, code, {**_request(), **patch})
    read.assert_not_called()
    factory.assert_not_called()


def test_credential_and_indeterminate_failures_are_redacted(tmp_path, wire):
    factory = wire(_response())
    key = tmp_path / ".gpt_apikey"
    key.chmod(0o644)
    _failure(tmp_path, "CREDENTIAL")
    factory.assert_not_called()
    key.chmod(0o600)
    con = factory.return_value
    con.request.side_effect = TimeoutError("synthetic-secret raw-error synthetic-input")
    _failure(tmp_path, "UNKNOWN")
    con.close.assert_called_once()


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (302, "INVALID_RESPONSE"),
        (401, "AUTH"),
        (403, "AUTH"),
        (503, "UNKNOWN"),
        (408, "UNKNOWN"),
    ],
)
def test_no_redirect_or_automatic_retry(tmp_path, wire, status, code):
    factory = wire(b"raw-error", status, {"Location": "https://example.invalid"})
    _failure(tmp_path, code)
    factory.assert_called_once()
    factory.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    ("code", "delay", "retry"),
    [
        ("rate_limit_exceeded", "2", 2.0),
        ("rate_limit_exceeded", None, None),
        ("rate_limit_exceeded", "-1", None),
        ("rate_limit_exceeded", "inf", None),
        ("insufficient_quota", "2", None),
    ],
)
def test_only_explicit_rate_limit_with_delay_permits_retry(tmp_path, wire, code, delay, retry):
    factory = wire({"error": {"code": code, "message": "raw-error"}}, 429, {"Retry-After": delay})
    error = _failure(tmp_path, "RATE_LIMIT" if retry else "UNKNOWN")
    assert error.retry_after == retry
    factory.return_value.request.assert_called_once()


@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        (("model",), "gpt-6.3-astra-unverified", "MODEL"),
        (("status",), "incomplete", "INCOMPLETE"),
        (("incomplete_details",), {"reason": "max_output_tokens"}, "INCOMPLETE"),
        (("service_tier",), "priority", "INVALID_RESPONSE"),
        (("output", 1, "content"), [{"type": "refusal", "refusal": "raw-error"}], "REFUSED"),
        (("output", 0, "type"), "function_call", "INVALID_RESPONSE"),
        (("output", 1, "role"), "user", "INVALID_RESPONSE"),
        (("usage", "total_tokens"), 31, "INVALID_RESPONSE"),
        (("usage", "input_tokens"), True, "INVALID_RESPONSE"),
        (("usage", "input_tokens_details", "cached_tokens"), 24, "INVALID_RESPONSE"),
        (
            ("usage", "input_tokens_details", "cache_write_tokens_details", "ttl_12h_tokens"),
            2,
            "INVALID_RESPONSE",
        ),
        (("usage", "output_tokens_details", "reasoning_tokens"), 8, "INVALID_RESPONSE"),
        (("max_output_tokens",), 1000, "INVALID_RESPONSE"),
    ],
)
def test_envelope_and_usage_must_match_request(tmp_path, wire, path, value, code):
    data = _response()
    current = data
    for part in path[:-1]:
        current = current[part]
    current[path[-1]] = value
    wire(data)
    error = _failure(tmp_path, code)
    if code not in {"REFUSED", "INCOMPLETE"}:
        assert error.usage is None


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("refusal", "REFUSED"),
        ("truncated", "INCOMPLETE"),
        ("partial_message", "INCOMPLETE"),
        ("invalid_json", "INVALID_RESPONSE"),
    ],
)
def test_failed_generation_has_only_verified_usage(tmp_path, wire, case, code):
    data = _response()
    message = data["output"][1]
    message["content"] = [{"type": "output_text", "text": "raw-error"}]
    if case == "refusal":
        message["content"] = [{"type": "refusal", "refusal": "raw-error"}]
    elif case == "truncated":
        data.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        data["output"].pop()  # Reasoning used the maximum before a message was started.
    elif case == "partial_message":
        message["status"] = "incomplete"
    wire(data)
    error = _failure(tmp_path, code)
    assert error.usage == Reply(
        response_id="resp_test",
        model=transport.MODEL,
        input_tokens=25,
        output_tokens=7,
        cached_tokens=3,
        cache_write_tokens=2,
        data={},
    )
    assert "raw-error" not in repr(vars(error))


@pytest.mark.parametrize("status", ["completed", "incomplete"])
@pytest.mark.parametrize(
    ("patch", "code"),
    [
        ({"model": "wrong"}, "MODEL"),
        ({"id": "raw-error"}, "INVALID_RESPONSE"),
        ({"service_tier": "priority"}, "INVALID_RESPONSE"),
        ({"usage": None}, "INVALID_RESPONSE"),
        ({"error": {"message": "raw-error"}}, "INVALID_RESPONSE"),
        ({"max_output_tokens": 101}, "INVALID_RESPONSE"),
    ],
)
def test_no_usage_from_unverified_failure(tmp_path, wire, status, patch, code):
    data = _response()
    data["output"][1]["content"] = [{"type": "refusal", "refusal": "raw-error"}]
    wire({**data, **patch, "status": status})
    assert _failure(tmp_path, code).usage is None


def test_incomplete_unpriced_context_cannot_refund_reservation(tmp_path, wire):
    data = _response()
    data["status"] = "incomplete"
    data["usage"].update(input_tokens=272001, total_tokens=272008)
    wire(data)
    assert _failure(tmp_path, "INVALID_RESPONSE").usage is None


@pytest.mark.parametrize(
    "text",
    [
        '{"a":1,"a":2}',
        '{"a":{"b":1,"b":2}}',
        '{"v":NaN}',
        '{"v":Infinity}',
        '{"v":1e999}',
        "[]",
        "raw-error",
        '{"x":1}{}',
    ],
)
def test_strict_json_object_only(tmp_path, wire, text):
    data = _response()
    data["output"][1]["content"][0]["text"] = text
    wire(data)
    _failure(tmp_path, "INVALID_RESPONSE")


def test_duplicate_envelope_or_output_and_payload_bound(tmp_path, wire):
    data = _response()
    data["output"].append(data["output"][1])
    wire(data)
    _failure(tmp_path, "INVALID_RESPONSE")
    wire(b'{"id":"resp_test","id":"resp_test"}')
    _failure(tmp_path, "INVALID_RESPONSE")
    wire(b"x" * (transport._MAX_BYTES + 1))
    _failure(tmp_path, "INVALID_RESPONSE")
