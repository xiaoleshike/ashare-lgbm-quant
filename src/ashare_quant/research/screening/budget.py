"""Conservative spend reservations shared by daily runs, retries and manual recovery."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from ashare_quant.data.exceptions import DataValidationError

if TYPE_CHECKING:
    from .transport import Reply

_SHORT_CONTEXT = 272_000
_PROTOCOL_TOKENS = 1_024
_SHANGHAI = ZoneInfo("Asia/Shanghai")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY NOT NULL,
    local_day TEXT NOT NULL,
    reserved INTEGER NOT NULL CHECK (reserved > 0),
    state TEXT NOT NULL CHECK (state IN ('reserved','settled','released')),
    paid INTEGER CHECK (paid >= 0),
    CHECK ((state = 'settled') = (paid IS NOT NULL))
) STRICT
"""


def estimate(body: dict[str, Any]) -> int:
    """Upper bound in micro-USD at the configured short-context standard rates."""
    maximum = body.get("max_output_tokens")
    if type(maximum) is not int or maximum <= 0:
        raise DataValidationError("SCREEN_MAX_OUTPUT_INVALID")
    try:
        compact = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        inputs = len(compact.encode("utf-8")) + _PROTOCOL_TOKENS
    except (TypeError, ValueError):
        raise DataValidationError("SCREEN_REQUEST_INVALID") from None
    if inputs > _SHORT_CONTEXT:
        raise DataValidationError("SCREEN_CONTEXT_LIMIT")
    # A dollar per million tokens is one micro-dollar per token.
    return inputs * 10 + maximum * 40


def charge(reply: Reply) -> int:
    """Validate and recompute standard short-context usage in micro-USD."""
    inputs, outputs = reply.input_tokens, reply.output_tokens
    read, written = reply.cached_tokens, reply.cache_write_tokens
    if (
        any(type(v) is not int or v < 0 for v in (inputs, outputs, read, written))
        or not 0 < inputs <= _SHORT_CONTEXT
        or not outputs
        or read + written > inputs
    ):
        raise DataValidationError("SCREEN_USAGE_INVALID")
    # Cached read and write counts are disjoint subsets of input_tokens. Round
    # the $0.40/M component up to a single micro-dollar once per response.
    return (inputs - read - written) * 8 + (2 * read + 4) // 5 + written * 10 + outputs * 40


def _limit(usd: float) -> int:
    if type(usd) in (float, int):
        limit = Decimal(str(usd))
        if limit.is_finite() and 0 <= limit <= Decimal(2**63 - 1) / 1_000_000:
            return int(limit * 1_000_000)
    raise DataValidationError("SCREEN_BUDGET_INVALID")


def _local_day(now: datetime) -> str:
    if now.utcoffset() is None:
        raise DataValidationError("SCREEN_BUDGET_TIME_INVALID")
    return now.astimezone(_SHANGHAI).date().isoformat()


def _totals(db: sqlite3.Connection, day: str) -> dict[str, int]:
    rows = db.execute(
        """
        SELECT local_day = ?, state, SUM(COALESCE(paid, reserved))
        FROM requests
        WHERE substr(local_day,1,7) = ? AND state != 'released'
        GROUP BY local_day = ?, state
        """,
        (day, day[:7], day),
    )
    result = dict(
        daily_micro_usd=0,
        monthly_micro_usd=0,
        daily_reserved_micro_usd=0,
        monthly_reserved_micro_usd=0,
    )
    for today, state, value in rows:
        result["monthly_micro_usd"] += value
        if today:
            result["daily_micro_usd"] += value
        if state == "reserved":
            result["monthly_reserved_micro_usd"] += value
            if today:
                result["daily_reserved_micro_usd"] += value
    return result


class Budget:
    """Charge by Shanghai request date. An interrupted request remains reserved indefinitely."""

    def __init__(self, runs_root: Path, daily_usd: float = 2.0, monthly_usd: float = 40.0) -> None:
        self.path = runs_root.resolve() / "ai_screening" / "budget.sqlite3"
        self.daily = _limit(daily_usd)
        self.monthly = _limit(monthly_usd)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            if self.path.parent.is_symlink() or self.path.is_symlink():
                raise DataValidationError("SCREEN_BUDGET_UNAVAILABLE")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
                # Hold the write lock across the limits check AND the insert.
                # The network call must occur only after commit.
                db.execute("BEGIN IMMEDIATE")
                db.execute(_SCHEMA)
                yield db
        except (sqlite3.Error, OSError, OverflowError):
            raise DataValidationError("SCREEN_BUDGET_UNAVAILABLE") from None

    def totals(self, now: datetime) -> dict[str, int]:
        """Daily/monthly charged plus outstanding amounts, and the outstanding subset."""
        day = _local_day(now)
        with self._transaction() as db:
            return _totals(db, day)

    def reserve(self, request_id: str, body: dict[str, Any], now: datetime) -> int:
        """Atomically authorize one attempt. Even a released ID cannot be reused."""
        if not isinstance(request_id, str) or not request_id.strip():
            raise DataValidationError("SCREEN_RESERVATION_CONFLICT")
        amount, day = estimate(body), _local_day(now)
        with self._transaction() as db:
            if db.execute("SELECT 1 FROM requests WHERE request_id=?", (request_id,)).fetchone():
                raise DataValidationError("SCREEN_RESERVATION_CONFLICT")
            totals = _totals(db, day)
            if (
                totals["daily_micro_usd"] + amount > self.daily
                or totals["monthly_micro_usd"] + amount > self.monthly
            ):
                raise DataValidationError("SCREEN_BUDGET_EXCEEDED")
            db.execute(
                """INSERT INTO requests (request_id, local_day, reserved, state)
                   VALUES (?,?,?,'reserved')""",
                (request_id, day, amount),
            )
        return amount

    def settle(self, request_id: str, reply: Reply) -> int:
        """Account for valid usage even when the generated content failed later validation."""
        paid = charge(reply)
        with self._transaction() as db:
            row = db.execute(
                """UPDATE requests SET state='settled', paid=?
                   WHERE request_id=? AND state='reserved' RETURNING reserved""",
                (paid, request_id),
            ).fetchone()
            if row is None:
                raise DataValidationError("SCREEN_RESERVATION_CONFLICT")
        # Never roll back a known cost. An estimate violation stops this workflow.
        if paid > row[0]:
            raise DataValidationError("SCREEN_BUDGET_OVERRUN")
        return paid

    def release(self, request_id: str) -> None:
        """Refund only an attempt known not to have been accepted by the provider."""
        with self._transaction() as db:
            cursor = db.execute(
                "UPDATE requests SET state='released' WHERE request_id=? AND state='reserved'",
                (request_id,),
            )
            if cursor.rowcount != 1:
                raise DataValidationError("SCREEN_RESERVATION_CONFLICT")
