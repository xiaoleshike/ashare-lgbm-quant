"""Project-local MCP stdio bridge. Not an ingestion source or a generic proxy."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

CONFIG = Path.home() / ".config/ashare-lgbm-quant/tushare_mcp_server.json"
VERSION = "2025-06-18"
CLIENT = {"name": "ashare-readonly", "version": "1.0"}
# Canonical inputSchema digests from the approved discovery, not remote descriptions.
SCHEMAS = {
    "trade_cal": "1df72729bf9808571d0559e53a6850ba3e527cadf485c0e36a9a47659d93341d",
    "daily": "ec10409543d1ae690de2b5da5893a0e69387cdd5a398f976fb04d187fc632ae1",
}
FIELDS = {
    "trade_cal": ["exchange", "cal_date", "is_open", "pretrade_date"],
    "daily": ["ts_code", "trade_date", "open", "high", "low", "close", "vol"],
}
DATE = {"type": "string", "pattern": "^[0-9]{8}$"}
INPUTS = {
    "trade_cal": {"start_date": DATE, "end_date": DATE},
    "daily": {
        "ts_code": {"type": "string", "pattern": r"^[0-9]{6}\.(SH|SZ|BJ)$"},
        "trade_date": DATE,
    },
}
DESCRIPTIONS = {
    "trade_cal": "Read the SSE calendar for 1 to 7 calendar days (YYYYMMDD), including closures.",
    "daily": "Read one mainland stock's unadjusted daily quote for one date (YYYYMMDD).",
}


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _url(path: Path) -> str:
    directory = path.parent.lstat()
    if (directory.st_uid, directory.st_mode) != (os.getuid(), stat.S_IFDIR | 0o700):
        raise ValueError("unsafe settings directory")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        info = os.fstat(f.fileno())
        if (
            (info.st_uid, info.st_mode) != (os.getuid(), stat.S_IFREG | 0o600)
            or info.st_nlink != 1
            or info.st_size > 4096
        ):
            raise ValueError("unsafe settings file")
        config = json.loads(f.read(4097), object_pairs_hook=_unique)
    (server,) = config["mcpServers"].values()
    url = server["url"]
    if (
        set(config) != {"mcpServers"}
        or set(server) != {"url"}
        or not re.fullmatch(r"https://api\.tushare\.pro/mcp/\?token=[A-Za-z0-9._-]{16,512}", url)
    ):
        raise ValueError("unsupported MCP configuration")
    return str(url)


def _no_redirect(response: requests.Response, **_: object) -> None:
    response.headers.pop("Location", None)


def _post(
    session: requests.Session, url: str, method: str, params: dict[str, Any], rpc_id: int | None
) -> dict[str, Any]:
    body: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
    if rpc_id is not None:
        body["id"] = rpc_id
    with session.post(
        url,
        json=body,
        timeout=(4, 12),
        stream=True,
        allow_redirects=False,
        hooks={"response": _no_redirect},
    ) as response:
        if rpc_id is None and response.status_code == 202:
            return {}
        if (
            response.status_code != 200
            or response.headers.get("Content-Encoding", "identity") != "identity"
        ):
            raise ValueError("MCP request refused")
        if method == "initialize" and "Mcp-Session-Id" in response.headers:
            sid = response.headers["Mcp-Session-Id"]
            if not re.fullmatch(r"[!-~]{1,256}", sid):
                raise ValueError("invalid session")
            session.headers["Mcp-Session-Id"] = sid
        limit = 4 * 1024 * 1024 if method == "tools/list" else 64 * 1024
        raw = bytearray()
        for chunk in response.iter_content(16384):
            if len(raw) + len(chunk) > limit:
                raise ValueError("oversized response")
            raw.extend(chunk)
        mime = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
        text = raw.decode("utf-8")
        if mime == "text/event-stream":
            text = "\n".join(s[5:].strip() for s in text.splitlines() if s.startswith("data:"))
        elif mime != "application/json":
            raise ValueError("unexpected response type")
        reply = json.loads(text, object_pairs_hook=_unique)
        if (
            reply.get("id") != rpc_id
            or reply.get("jsonrpc") != "2.0"
            or "error" in reply
            or not isinstance(reply.get("result"), dict)
        ):
            raise ValueError("unexpected RPC reply")
        return dict(reply["result"])


def _remote(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    url = _url(CONFIG)
    with requests.Session() as session:
        session.trust_env = False
        session.headers.update(
            {"Accept": "application/json, text/event-stream", "Accept-Encoding": "identity"}
        )
        hello = _post(
            session,
            url,
            "initialize",
            {
                "protocolVersion": VERSION,
                "capabilities": {},
                "clientInfo": CLIENT,
            },
            1,
        )
        if hello.get("protocolVersion") != VERSION:
            raise ValueError("unexpected MCP version")
        session.headers["MCP-Protocol-Version"] = VERSION
        _post(session, url, "notifications/initialized", {}, None)
        catalog = _post(session, url, "tools/list", {}, 2)
        (tool,) = (t for t in catalog["tools"] if t["name"] == name)
        schema = json.dumps(
            tool["inputSchema"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        if (
            catalog.get("nextCursor")
            or hashlib.sha256(schema.encode()).hexdigest() != SCHEMAS[name]
        ):
            raise ValueError("tool contract changed")
        return _post(session, url, "tools/call", {"name": name, "arguments": arguments}, 3)


def _day(value: str) -> date:
    if not re.fullmatch(r"[0-9]{8}", value):
        raise ValueError("invalid date")
    return date.fromisoformat(value)


def _call(name: str, args: dict[str, str]) -> list[dict[str, Any]]:
    if set(args) != set(INPUTS[name]):
        raise ValueError("invalid arguments")
    query: dict[str, Any] = {**args, "fields": list(FIELDS[name])}
    if name == "trade_cal":
        first, last = _day(args["start_date"]), _day(args["end_date"])
        if not 0 <= (last - first).days < 7:
            raise ValueError("invalid range")
        query["exchange"] = "SSE"
    else:
        if not re.fullmatch(INPUTS[name]["ts_code"]["pattern"], args["ts_code"]):
            raise ValueError("invalid security")
        _day(args["trade_date"])
    result = _remote(name, query)
    if result.get("isError", False) is not False:
        raise ValueError("tool refused request")
    # Accept structured records or FastMCP's JSON text blocks. Never relay free text.
    data = result.get("structuredContent")
    if data is None:
        data = []
        for block in result["content"]:
            if block["type"] != "text":
                raise ValueError("unexpected content")
            parsed = json.loads(block["text"], object_pairs_hook=_unique)
            data.extend(parsed if isinstance(parsed, list) else [parsed])
    if isinstance(data, dict):
        data = data.get("result", data.get("data"))
    if not isinstance(data, list) or any(set(row) != set(FIELDS[name]) for row in data):
        raise ValueError("unexpected tool schema")
    if name == "trade_cal":
        if len(data) != (last - first).days + 1:
            raise ValueError("calendar gap")
        data.sort(key=lambda row: row["cal_date"])
        previous = None
        for i, row in enumerate(data):
            day = _day(row["cal_date"])
            prior = _day(row["pretrade_date"])
            if (
                day != first + timedelta(days=i)
                or row["exchange"] != "SSE"
                or type(row["is_open"]) not in (int, str)
                or str(row["is_open"]) not in {"0", "1"}
                or prior >= day
                or (previous is not None and prior != previous)
            ):
                raise ValueError("calendar inconsistency")
            previous = day if int(row["is_open"]) else prior
    elif len(data) > 1 or any(
        row["ts_code"] != args["ts_code"]
        or row["trade_date"] != args["trade_date"]
        or any(
            type(row[k]) not in (int, float) or not math.isfinite(row[k]) for k in FIELDS[name][2:]
        )
        for row in data
    ):
        raise ValueError("invalid quote")
    return data


def dispatch(request: dict[str, Any]) -> dict[str, Any] | None:
    if "id" not in request:
        return None
    reply: dict[str, Any] = {"jsonrpc": "2.0", "id": request["id"]}
    method = request.get("method")
    params = request.get("params", {})
    if request.get("jsonrpc") != "2.0" or not isinstance(params, dict):
        reply["error"] = {"code": -32600, "message": "Invalid request"}
    elif method == "initialize":
        version = params.get("protocolVersion")
        reply["result"] = {
            "protocolVersion": version
            if version in (VERSION, "2025-11-25", "2025-03-26")
            else VERSION,
            "serverInfo": CLIENT,
            "capabilities": {"tools": {}},
        }
    elif method == "ping":
        reply["result"] = {}
    elif method == "tools/list":
        reply["result"] = {
            "tools": [
                {
                    "name": name,
                    "description": DESCRIPTIONS[name],
                    "inputSchema": {
                        "type": "object",
                        "properties": inputs,
                        "required": list(inputs),
                        "additionalProperties": False,
                    },
                }
                for name, inputs in INPUTS.items()
            ]
        }
    elif method == "tools/call":
        try:
            rows = _call(params["name"], params["arguments"])
            reply["result"] = {
                "content": [{"type": "text", "text": json.dumps(rows, allow_nan=False)}]
            }
        except Exception:
            # Transport exceptions may include the credential-bearing request URL.
            reply["result"] = {
                "isError": True,
                "content": [{"type": "text", "text": "Query refused or response unverified."}],
            }
    else:
        reply["error"] = {"code": -32601, "message": "Method not found"}
    return reply


def main() -> None:
    for line in sys.stdin.buffer:
        try:
            reply = dispatch(json.loads(line, object_pairs_hook=_unique))
        except Exception:
            reply = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Invalid JSON"},
            }
        if reply is not None:
            print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
