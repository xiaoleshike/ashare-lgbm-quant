"""Read-only Tushare cross-sections for checking production adjustment anchors."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import date
from http.client import HTTPSConnection

import numpy as np
import pandas as pd

from ashare_quant.config import AppSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError, TushareRequestError
from ashare_quant.data.ingestion import DataIngestionService, fields_param
from ashare_quant.data.tushare_client import TushareClient

_SPEC = get_dataset_spec("adj_factor")
_HOST = "api.waditu.com"
_URL = f"https://{_HOST}/dataapi"


def _safe_rejection(message: object) -> TushareRequestError:
    # The client logs retry exceptions. Retain its error classification without
    # forwarding provider text, which can echo request parameters.
    error = TushareRequestError(str(message))
    if TushareClient._is_permission_error(error):
        return TushareRequestError("permission denied")
    if TushareClient._is_parameter_error(error):
        return TushareRequestError("invalid parameter")
    if TushareClient._is_no_data_error(error):
        return TushareRequestError("no data")
    if TushareClient._is_rate_limit_error(error):
        limit = TushareClient._extract_rate_limit_per_minute(error)
        return TushareRequestError("rate limit" if limit is None else f"rate limit {limit}次/分钟")
    return TushareRequestError("adjustment anchor request failed")


class _AdjustmentAPI:
    """Single-endpoint transport, isolated from the SDK's default HTTP session."""

    def __init__(self, token: str) -> None:
        self._token = token

    def __getattr__(self, name: str) -> Callable[..., pd.DataFrame]:
        if name != _SPEC.endpoint:
            raise AttributeError(name)
        return self._query

    def _query(self, *, trade_date: str, fields: str) -> pd.DataFrame:
        body = json.dumps(
            {
                "api_name": _SPEC.endpoint,
                "params": {"trade_date": trade_date, "ts_type_name": _URL},
                "fields": fields,
                "token": self._token,
            }
        ).encode()
        try:
            # HTTPSConnection never follows redirects. Never forward the body
            # to a provider-selected destination, even for same-host redirects.
            connection = HTTPSConnection(_HOST, timeout=30)
            try:
                connection.request(
                    "POST", "/dataapi/adj_factor", body, {"Content-Type": "application/json"}
                )
                response = connection.getresponse()
                if response.status == 429:
                    raise TushareRequestError("rate limit")
                if response.status in (401, 403):
                    raise TushareRequestError("permission denied")
                if response.status != 200:
                    raise TushareRequestError("adjustment anchor HTTP failure")
                payload = json.loads(response.read())
            finally:
                connection.close()
        except TushareRequestError:
            raise
        except Exception:
            raise TushareRequestError("adjustment anchor transport failed") from None

        if not isinstance(payload, dict) or type(payload.get("code")) is not int:
            raise TushareRequestError("invalid adjustment anchor envelope")
        if payload["code"] != 0:
            raise _safe_rejection(payload.get("msg"))
        data = payload.get("data")
        if not isinstance(data, dict):
            raise TushareRequestError("missing adjustment anchor data")
        rows, count = data.get("items"), data.get("count")
        # With pagination disabled this endpoint can report count=0 even
        # when it returns a full market cross-section.
        if (
            data.get("has_more") is not False
            or data.get("fields") != list(_SPEC.fields)
            or not isinstance(rows, list)
            or not rows
            or type(count) is not int
            or count not in (0, len(rows))
            or any(
                not isinstance(row, list) or len(row) != 3 or type(row[2]) not in (float, int)
                for row in rows
            )
        ):
            raise TushareRequestError("incomplete adjustment anchor response")
        return pd.DataFrame(rows, columns=list(_SPEC.fields))


def probe_adjustments(settings: AppSettings, dates: tuple[str, ...]) -> pd.DataFrame:
    """Fetch each unique YYYYMMDD once, preserving raw codes and writing no partitions."""
    try:
        if not dates or len(set(dates)) != len(dates):
            raise ValueError
        for day in dates:
            if not re.fullmatch("[0-9]{8}", day):
                raise ValueError
            date.fromisoformat(day)
    except (TypeError, ValueError):
        raise DataValidationError("invalid adjustment anchor dates") from None

    try:
        client = DataIngestionService(settings, api_factory=_AdjustmentAPI)._get_client()
        frames: list[pd.DataFrame] = []
        for day in dates:
            frame = client.query(_SPEC.endpoint, trade_date=day, fields=fields_param(_SPEC))
            if (
                frame.empty
                or list(frame.columns) != list(_SPEC.fields)
                or not frame["trade_date"].eq(day).fillna(False).all()
                or not frame["ts_code"].str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", na=False).all()
                or not frame["ts_code"].is_unique
                or not np.isfinite(frame["adj_factor"]).all()
                or not frame["adj_factor"].gt(0).all()
            ):
                raise ValueError
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)
    except Exception:
        raise DataValidationError("adjustment anchor probe failed") from None
