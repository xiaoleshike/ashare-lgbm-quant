"""Check the forward edge of Paper ledgers before any portfolio is advanced."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.paper_trading.sessions import validate_account_history
from ashare_quant.paper_trading.storage import payload_sha256, read_ledger


def previous_sessions(raw_root: Path, as_of: str, exchange: str) -> dict[str, str]:
    """Map each open through this cutoff to its predecessor, never a future session."""
    calendar = raw_root / "trade_cal" / "**" / "*.parquet"
    with duckdb.connect() as connection:
        rows = connection.execute(
            """
            SELECT CAST(cal_date AS VARCHAR) AS day, CAST(is_open AS VARCHAR)
            FROM read_parquet(?, hive_partitioning=false)
            WHERE exchange=? AND CAST(cal_date AS VARCHAR)<=?
            ORDER BY day
            """,
            [str(calendar), exchange, as_of],
        ).fetchall()
    # A missing or conflicting calendar row cannot act as an exchange closure.
    flags: dict[str, bool | None] = {}
    for day, value in rows:
        flags[day] = (
            None if day in flags or value not in {"0", "1", "0.0", "1.0"} else value in {"1", "1.0"}
        )
    if flags.get(as_of) is not True:
        raise DataValidationError(f"not an open paper trading session: {as_of}")
    previous: dict[str, str] = {}
    last = ""
    gap = False
    for day in pd.date_range(min(flags), as_of).strftime("%Y%m%d"):
        if flags.get(day) is None:
            gap = True
        elif flags[day]:
            if gap and day == as_of:
                raise DataValidationError(f"unverified paper session calendar before {day}")
            previous[day] = "" if gap else last
            last = day
            gap = False
    return previous


def execution_id(portfolio_id: str, day: str, due: pd.DataFrame) -> str:
    ids = sorted(due["order_id"].astype(str)) if not due.empty else []
    return "execute_" + payload_sha256([portfolio_id, day, ids])[:20]


def _on(frame: pd.DataFrame, date: str) -> pd.DataFrame:
    return frame.loc[frame["as_of"].astype(str).eq(date)] if not frame.empty else frame


def _orders(orders: pd.DataFrame, day: str, portfolio_id: str) -> pd.DataFrame:
    selected = _on(orders, day)
    if selected.empty:
        return selected
    expected = [
        payload_sha256([portfolio_id, day, "next_open", code, source])
        for code, source in zip(
            selected["ts_code"], selected["source_signal_manifest_hash"], strict=True
        )
    ]
    if (
        not selected["portfolio_id"].eq(portfolio_id).all()
        or not selected["execution_rule"].eq("next_open").all()
        or selected["ts_code"].duplicated().any()
        or list(selected["order_id"]) != expected
    ):
        raise DataValidationError(f"invalid frozen paper order identity: {portfolio_id} {day}")
    return selected


def _require_settled(
    portfolio_id: str,
    day: str,
    prior: str,
    orders: pd.DataFrame,
    trades: pd.DataFrame,
    equity: pd.DataFrame,
) -> None:
    due = _orders(orders, prior, portfolio_id)
    confirmations = _on(trades, day)
    balance = _on(equity, day)
    run_id = execution_id(portfolio_id, day, due)
    binding = ["order_id", "ts_code", "portfolio_id", "source_signal_manifest_hash", "environment"]
    sources = sorted(set(due["source_signal_manifest_hash"])) if not due.empty else []
    if (
        len(balance) != 1
        or balance["run_id"].iat[0] != run_id
        or balance["portfolio_id"].iat[0] != portfolio_id
        or balance["source_signal_manifest_hash"].iat[0] != payload_sha256(sources)
        or len(confirmations) != len(due)
        or (
            not due.empty
            and (
                not confirmations["signal_date"].eq(prior).all()
                or not confirmations["run_id"].eq(run_id).all()
                or not confirmations["status"].isin(["filled", "rejected", "noop"]).all()
                or not confirmations[binding]
                .sort_values("order_id", ignore_index=True)
                .equals(due[binding].sort_values("order_id", ignore_index=True))
            )
        )
    ):
        raise DataValidationError(
            f"paper execution receipts differ from due orders: {portfolio_id} {day}"
        )


def preflight(
    roots: dict[str, Path],
    day: str,
    previous: dict[str, str],
    *,
    rebalance: bool,
) -> dict[str, pd.DataFrame]:
    """Return today's existing targets or uncommitted executions, across all accounts.

    Reconcile the last settled session and any signals after it. Older closed
    gaps require a separate audit. Never catch them up at today's opening price.
    """
    due_day = previous[day]
    if not rebalance and not due_day:
        raise DataValidationError(f"no previous trading session exists before {day}")
    plans: dict[str, pd.DataFrame] = {}
    due_accounts = 0
    later = False
    writes = False
    for portfolio_id, root in roots.items():
        folder = root / "sessions" / day
        pending = (folder / "pending.json").exists() and not (folder / "commit.json").exists()
        validate_account_history(root, day if pending and not rebalance else day + "~")
        orders = read_ledger(root / "orders.parquet")
        trades = read_ledger(root / "trades.parquet")
        equity = read_ledger(root / "equity_curve.parquet")
        positions = read_ledger(root / "positions.parquet")
        for frame in (orders, trades, equity, positions):
            if not frame.empty and frame["as_of"].astype(str).gt(day).any():
                later = True
        later |= any(p.name > day for p in (root / "sessions").glob("*") if p.is_dir())

        due = _orders(orders, due_day, portfolio_id)
        due_accounts += int(not due.empty)
        today = _orders(orders, day, portfolio_id)
        if not pending and not due.empty and not trades.empty:
            ids = set(due["order_id"])
            handled = ids & set(trades["order_id"])
            if handled and handled != ids:
                raise DataValidationError(
                    "partially confirmed legacy paper session requires recovery"
                )
            if handled and trades.loc[trades["order_id"].isin(ids), "as_of"].ne(day).any():
                raise DataValidationError("paper execution receipts have wrong date")

        settled = not pending and (
            (folder / "commit.json").exists()
            or not _on(equity, day).empty
            or not _on(trades, day).empty
            or not _on(positions, day).empty
        )
        anchor = ""
        if not equity.empty:
            past = equity["as_of"].astype(str)
            past = past.loc[past.lt(day)]
            if not past.empty:
                anchor = str(past.max())
                if not previous.get(anchor):
                    raise DataValidationError(f"missing paper session calendar for {anchor}")
                _require_settled(portfolio_id, anchor, previous[anchor], orders, trades, equity)
        if not orders.empty:
            dates = orders["as_of"].astype(str)
            if (dates.ge(anchor) & dates.lt(due_day)).any() or (
                rebalance and not settled and not due.empty
            ):
                raise DataValidationError(f"overdue paper orders require recovery: {portfolio_id}")
        if settled:
            _require_settled(portfolio_id, day, due_day, orders, trades, equity)
        if rebalance:
            plans[portfolio_id] = today
            writes |= today.empty
        elif not settled:
            if not equity.empty and pd.api.types.is_integer_dtype(equity["holdings_value"]):
                raise DataValidationError(
                    f"integer paper holdings ledger requires offline migration: {portfolio_id}"
                )
            if not today.empty:
                raise DataValidationError("cannot execute after same-day paper orders were frozen")
            plans[portfolio_id] = due
            writes = True
    if later and writes:
        raise DataValidationError("cannot backdate a paper write before later account state")
    if 0 < due_accounts < len(roots):
        raise DataValidationError("incomplete paper signal across portfolios")
    return plans
