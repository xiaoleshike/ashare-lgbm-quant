"""One direct, non-streaming Responses request. The caller reserves and retries."""

from __future__ import annotations

import http.client
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import credentials
from .budget import charge

MODEL = "gpt-6.3-astra"
_MAX_BYTES = 2 * 1024 * 1024
_KEYS = {
    "model",
    "store",
    "service_tier",
    "instructions",
    "input",
    "text",
    "reasoning",
    "max_output_tokens",
}


class ScreenError(Exception):
    """Only local status, retry timing and verified, content-free usage may escape."""

    def __init__(
        self, code: str, retry_after: float | None = None, *, usage: Reply | None = None
    ) -> None:
        self.code = code
        self.retry_after = retry_after
        self.usage = usage.model_copy(update={"data": {}}) if usage is not None else None
        super().__init__(code)


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    response_id: str = Field(min_length=1)
    model: str
    input_tokens: int = Field(gt=0)
    output_tokens: int = Field(gt=0)
    cached_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    data: dict[str, Any]


def _check(valid: bool, code: str = "INVALID_RESPONSE") -> None:
    if not valid:
        raise ScreenError(code)


def _encode(body: dict[str, Any], timeout: float) -> bytes:
    fmt = body["text"]["format"]
    _check(body["model"] == MODEL, "MODEL")
    _check(
        body.keys() == _KEYS
        and body["store"] is False
        and body["service_tier"] == "default"
        and isinstance(body["input"], str)
        and isinstance(body["instructions"], str)
        and body["text"].keys() == {"format"}
        and fmt.keys() == {"type", "name", "schema", "strict"}
        and fmt["type"] == "json_schema"
        and fmt["strict"] is True
        and isinstance(fmt["schema"], dict)
        and body["reasoning"].keys() == {"effort"}
        and body["reasoning"]["effort"] in ("low", "medium", "high")
        and type(body["max_output_tokens"]) is int
        and body["max_output_tokens"] > 0
        and math.isfinite(timeout)
        and timeout > 0,
        "INVALID_REQUEST",
    )
    return json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    _check(len(result) == len(pairs))
    return result


def _finite(text: str) -> float:
    number = float(text)
    _check(math.isfinite(number))
    return number


def _object(text: str) -> dict[str, Any]:
    obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)
    if not isinstance(obj, dict):
        raise ScreenError("INVALID_RESPONSE")
    return obj


def _count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ScreenError("INVALID_RESPONSE")
    return value


def _verified_usage(data: dict[str, Any], limit: int) -> Reply:
    """Verify identity and billing independently of the generated answer."""
    _check(data["status"] in ("completed", "incomplete") and data.get("error") is None)
    _check(data.get("model") == MODEL, "MODEL")
    _check(re.fullmatch(r"resp_[a-zA-Z0-9_-]{1,160}", data["id"]) is not None)
    _check(data["service_tier"] == "default" and not data.get("tools"))
    _check(data.get("store", False) is False)
    _check(_count(data.get("max_output_tokens", limit)) == limit)
    usage = data["usage"]
    inputs = _count(usage["input_tokens"])
    outputs = _count(usage["output_tokens"])
    _check(_count(usage["total_tokens"]) == inputs + outputs and outputs <= limit)
    _check(_count(usage.get("output_tokens_details", {}).get("reasoning_tokens", 0)) <= outputs)
    details = usage["input_tokens_details"]
    cached = _count(details["cached_tokens"])
    written = _count(details.get("cache_write_tokens", 0))
    _check(cached + written <= inputs)
    ttl = details.get("cache_write_tokens_details")
    if ttl is not None:
        _check(_count(ttl.get("ttl_12h_tokens", 0)) == 0)
        _check(_count(ttl.get("ttl_30m_tokens", 0)) == written)
    metering = Reply(
        response_id=data["id"],
        model=MODEL,
        input_tokens=inputs,
        output_tokens=outputs,
        cached_tokens=cached,
        cache_write_tokens=written,
        data={},
    )
    charge(metering)  # Includes the short-context boundary used by the ledger.
    return metering


def _parse(data: dict[str, Any], limit: int) -> Reply:
    metering = _verified_usage(data, limit)
    _check(isinstance(data["output"], list))
    messages = [item for item in data["output"] if item["type"] != "reasoning"]
    _check(all(item["type"] == "message" and item["role"] == "assistant" for item in messages))
    if data["status"] == "incomplete" or data.get("incomplete_details") is not None:
        raise ScreenError("INCOMPLETE", usage=metering)
    _check(len(messages) == 1)
    message = messages[0]
    if message["status"] != "completed":
        raise ScreenError("INCOMPLETE", usage=metering)
    content = message["content"]
    _check(isinstance(content, list))
    if message.get("refusal") is not None or any(
        item["type"] == "refusal" or item.get("refusal") is not None for item in content
    ):
        raise ScreenError("REFUSED", usage=metering)
    _check(len(content) == 1 and content[0]["type"] == "output_text")
    _check(isinstance(content[0]["text"], str))
    try:
        result = _object(content[0]["text"])
    except (ScreenError, ValueError, RecursionError):
        raise ScreenError("INVALID_RESPONSE", usage=metering) from None
    return metering.model_copy(update={"data": result})


def _receive(response: http.client.HTTPResponse, deadline: float, limit: int) -> Reply:
    if response.status in (401, 403):
        raise ScreenError("AUTH")
    if response.status >= 500 or response.status == 408:
        raise ScreenError("UNKNOWN")
    _check(response.status in (200, 429))
    payload = bytearray()
    while len(payload) <= _MAX_BYTES:
        chunk = response.read1(min(65536, _MAX_BYTES + 1 - len(payload)))
        _check(time.monotonic() < deadline, "UNKNOWN")
        if not chunk:
            break
        payload.extend(chunk)
    _check(len(payload) <= _MAX_BYTES)
    size = response.getheader("Content-Length")
    _check(size is None or int(size) == len(payload), "UNKNOWN")
    data = _object(payload.decode("utf-8"))
    if response.status == 429:
        delay = response.getheader("Retry-After")
        if (
            data.keys() == {"error"}
            and data["error"].get("code") == "rate_limit_exceeded"
            and delay is not None
            and delay.isascii()
            and delay.isdecimal()
            and math.isfinite(float(delay))
        ):
            raise ScreenError("RATE_LIMIT", float(delay))
        raise ScreenError("UNKNOWN")
    return _parse(data, limit)


def _exchange(project_root: Path, body: dict[str, Any], timeout: float) -> Reply | ScreenError:
    phase = "INVALID_REQUEST"
    try:
        payload = _encode(body, timeout)
        phase = "CREDENTIAL"
        key = credentials.read_api_key(project_root)
        phase = "UNKNOWN"
        deadline = time.monotonic() + timeout
        con = http.client.HTTPSConnection("api.openai.com", timeout=timeout)
        try:
            con.set_debuglevel(0)
            con.request(
                "POST",
                "/v1/responses",
                body=payload,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
            )
            remaining = deadline - time.monotonic()
            _check(remaining > 0, "UNKNOWN")
            if con.sock is not None:
                con.sock.settimeout(remaining)
            response = con.getresponse()
            phase = "INVALID_RESPONSE"
            return _receive(response, deadline, body["max_output_tokens"])
        finally:
            con.close()
    except ScreenError as error:
        return ScreenError(error.code, error.retry_after, usage=error.usage)
    except (OSError, http.client.HTTPException):
        return ScreenError("CREDENTIAL" if phase == "CREDENTIAL" else "UNKNOWN")
    except Exception:
        return ScreenError(phase)


def send(project_root: Path, body: dict[str, Any], timeout: float) -> Reply:
    """Call only after reservation. Never propagate provider, key or parser exceptions."""
    result = _exchange(project_root, body, timeout)
    # Keep key, serialized inputs and provider exception frames off the traceback.
    del body
    if isinstance(result, ScreenError):
        raise result from None
    return result
