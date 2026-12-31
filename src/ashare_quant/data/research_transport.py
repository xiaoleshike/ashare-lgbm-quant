"""Single-attempt HTTPS transport for the bounded research feeds (Tushare doc 130)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import pandas as pd
import requests
from pydantic import SecretStr

from ashare_quant.data import research_feeds
from ashare_quant.data.exceptions import DataValidationError, TushareRequestError, TushareTokenError
from ashare_quant.data.source_policy import require_active_datasets
from ashare_quant.data.tushare_client import TushareClient

_URL = "https://api.tushare.pro"
_MAX_BYTES = 8 * 1024 * 1024

type QuotePage = tuple[dict[str, str | int], bytes]
_quote_pages: ContextVar[tuple[str, list[QuotePage]] | None] = ContextVar(
    "quote_pages", default=None
)


@contextmanager
def capture_quote_pages(endpoint: str) -> Iterator[list[QuotePage]]:
    """Retain successful pages for one isolated quote call, never the request envelope."""
    pages: list[QuotePage] = []
    handle = _quote_pages.set((endpoint, pages))
    try:
        yield pages
    finally:
        _quote_pages.reset(handle)


def _check_params(name: str, params: dict[str, str | int]) -> None:
    feed = research_feeds.FEEDS[name]
    limit = params.get("limit", feed.limit)
    offset = params.get("offset", 0)
    query = {k: v for k, v in params.items() if k not in ("limit", "offset")}
    day = query.get("start_date" if feed.date_arg == "range" else feed.date_arg, "")
    code = query.get(feed.code_arg)
    if feed.fields:
        query["fields"] = feed.fields
    if (
        type(limit) is not int
        or not 1 <= limit <= feed.limit
        or type(offset) is not int
        or not 0 <= offset < research_feeds.MAX_PAGES * limit
        or not isinstance(day, str)
        or (code is not None and not isinstance(code, str))
        or query not in research_feeds._requests(name, day, code)
    ):
        raise TushareRequestError("invalid parameter for research feed")
    try:
        research_feeds.check_scope((name,), code)
        if feed.date_arg:
            research_feeds.check_window(name, day, day)
    except (DataValidationError, ValueError):
        raise TushareRequestError("invalid parameter for research feed") from None


def _rejection(code: int, message: object) -> TushareRequestError:
    # The client logs retry exceptions. Only send back known markers, never provider text.
    error = TushareRequestError(message[:512] if isinstance(message, str) else "")
    if TushareClient._is_rate_limit_error(error):
        limit = TushareClient._extract_rate_limit_per_minute(error)
        if limit is not None and 0 < limit <= 1_000_000:
            return TushareRequestError(f"rate limit {limit}次/分钟")
        return TushareRequestError("rate limit")
    # An ambiguous 40203 must not become a permission skip on the code alone.
    if code == 40204 or TushareClient._is_permission_error(error):
        return TushareRequestError("permission denied")
    if code == 40101 or TushareClient._is_parameter_error(error):
        return TushareRequestError("invalid parameter")
    if TushareClient._is_no_data_error(error):
        return TushareRequestError("no data")
    return TushareRequestError("research request rejected")


def _frame(payload: object, *, preserve_scalars: bool = False) -> pd.DataFrame:
    if (
        not isinstance(payload, dict)
        or type(payload.get("code")) is not int
        or not isinstance(payload.get("msg"), str | None)
    ):
        raise TushareRequestError("invalid research envelope")
    if payload["code"] != 0:
        raise _rejection(payload["code"], payload.get("msg"))
    data = payload.get("data")
    if not isinstance(data, dict):
        raise TushareRequestError("missing research data")
    fields, rows = data.get("fields"), data.get("items")
    if (
        not isinstance(fields, list)
        or not fields
        or not all(isinstance(field, str) and field.strip() for field in fields)
        or len(set(fields)) != len(fields)
        or not isinstance(rows, list)
        or any(not isinstance(row, list) or len(row) != len(fields) for row in rows)
        or any(
            isinstance(cell, (list, dict)) or (isinstance(cell, float) and not math.isfinite(cell))
            for row in rows
            for cell in row
        )
    ):
        raise TushareRequestError("invalid research table")

    # A nullable integer column must not pass through float64 before capture.
    frame = pd.DataFrame(rows, columns=fields, dtype=object if preserve_scalars else None)
    for source in (payload, data):
        if "has_more" in source:
            more = source["has_more"]
            if type(more) not in (bool, int) or more not in (0, 1):
                raise TushareRequestError("invalid research has_more")
            if frame.attrs.setdefault("has_more", bool(more)) != more:
                raise TushareRequestError("conflicting research has_more")
    return frame


def _discard_location(response: requests.Response, **_: object) -> None:
    # Even with redirects disabled, Requests can drain the entire redirect body
    # while preparing Response.next. Reject by status without preparing that request.
    response.headers.pop("Location", None)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise TushareRequestError("duplicate research JSON key")
    return result


def _read(response: requests.Response) -> bytes:
    if response.status_code == 429:
        raise TushareRequestError("rate limit")
    if response.status_code in (401, 403):
        raise TushareRequestError("permission denied")
    if response.status_code in (400, 422):
        raise TushareRequestError("invalid parameter")
    if response.status_code != 200:
        raise TushareRequestError("research HTTP failure")
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise TushareRequestError("unexpected research response encoding")
    length = response.headers.get("Content-Length")
    if length is not None and not 0 <= int(length) <= _MAX_BYTES:
        raise TushareRequestError("invalid research response length")
    body = bytearray()
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if len(body) + len(chunk) > _MAX_BYTES:
            raise TushareRequestError("research response too large")
        body.extend(chunk)
    if length is not None and len(body) != int(length):
        raise TushareRequestError("inconsistent research response length")
    return bytes(body)


def decode_response(raw: bytes, *, preserve_scalars: bool = False) -> pd.DataFrame:
    """Apply the same size, JSON, envelope and table checks to live and frozen pages."""
    if len(raw) > _MAX_BYTES:
        raise TushareRequestError("research response too large")
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    return _frame(payload, preserve_scalars=preserve_scalars)


def _post(
    body: dict[str, str | dict[str, str | int]], *, preserve_scalars: bool = False
) -> pd.DataFrame:
    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.post(
                _URL,
                json=body,
                headers={"Accept-Encoding": "identity"},
                hooks={"response": _discard_location},
                verify=True,
                allow_redirects=False,
                timeout=(5, 30),
                stream=True,
            ) as response:
                raw = _read(response)
                frame = decode_response(raw, preserve_scalars=preserve_scalars)
                capture = _quote_pages.get()
                if capture is not None:
                    endpoint, pages = capture
                    params, token = body["params"], body["token"]
                    if (
                        body["api_name"] != endpoint
                        or body["fields"] != ""
                        or not isinstance(params, dict)
                        or not isinstance(token, str)
                        or token.encode() in raw
                    ):
                        raise TushareRequestError("unsafe board capture")
                    pages.append((params.copy(), raw))
                return frame
    except TushareRequestError:
        raise
    except Exception:
        # Requests exceptions can carry the prepared request, including its JSON body.
        failure = TushareRequestError("research transport or decoding failure")
    raise failure


class ObservationTransport:
    """Preserve has_more for the paginated disclosures and option universe."""

    def __init__(self, token: str) -> None:
        self._token = SecretStr(token)

    def __getattr__(self, name: str) -> Callable[..., pd.DataFrame]:
        from ashare_quant.data.datasets import DATASET_SPECS
        from ashare_quant.data.paged_observations import check_request

        spec = DATASET_SPECS.get(name)
        if spec is None or spec.fetch_mode not in {"paged_events", "paged_options"}:
            raise AttributeError("unsupported observation endpoint")

        def query(**params: str | int) -> pd.DataFrame:
            check_request(spec, params)
            return _post(
                {
                    "api_name": name,
                    "params": params,
                    "fields": "",
                    "token": self._token.get_secret_value(),
                },
                preserve_scalars=True,
            )

        return query


class BoardBackfillTransport:
    """Only the bounded board CLI and its calendar use this HTTPS adapter."""

    def __init__(self, token: str) -> None:
        self._token = SecretStr(token)

    def __getattr__(self, name: str) -> Callable[..., pd.DataFrame]:
        from ashare_quant.data.datasets import DATASET_SPECS

        spec = DATASET_SPECS.get(name)
        if spec is None or (name != "trade_cal" and spec.fetch_mode != "board_day"):
            raise AttributeError("unsupported board endpoint")

        def query(**params: str | int) -> pd.DataFrame:
            require_active_datasets((name,))
            fields = params.pop("fields", "")
            if fields != ",".join(spec.fields):
                raise TushareRequestError("invalid board fields")
            if name == "trade_cal":
                days = research_feeds.checked_days(
                    str(params["start_date"]), str(params["end_date"])
                )
                if len(days) > 7:
                    raise DataValidationError("oversized board calendar request")
            else:
                day = str(params["trade_date"])
                research_feeds.checked_days(day, day)
                if not 0 < int(params["limit"]) <= (spec.response_row_limit or 6000) or not (
                    0 <= int(params["offset"]) <= 100_000
                ):
                    raise DataValidationError("invalid board page")
            return _post(
                {
                    "api_name": name,
                    "params": params,
                    "fields": fields,
                    "token": self._token.get_secret_value(),
                }
            )

        return query


class ResearchTransport:
    """TushareClient API factory; pacing, retries and pagination belong to the caller."""

    def __init__(self, token: str) -> None:
        if not token.strip():
            raise TushareTokenError("empty research token")
        self._token = SecretStr(token)

    def __getattr__(self, name: str) -> Callable[..., pd.DataFrame]:
        if name not in research_feeds.FEEDS:
            raise AttributeError("unsupported research endpoint")
        fields = research_feeds.FEEDS[name].fields

        def query(**params: str | int) -> pd.DataFrame:
            require_active_datasets((name,))
            if params.pop("fields", fields) != fields:
                raise TushareRequestError("invalid parameter: research fields")
            _check_params(name, params)
            return _post(
                {
                    "api_name": name,
                    "params": params,
                    "fields": fields,
                    "token": self._token.get_secret_value(),
                }
            )

        return query
