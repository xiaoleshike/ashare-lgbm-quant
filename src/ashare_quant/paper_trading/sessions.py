"""Commit visibility and read-back integrity for paper account sessions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.paper_trading.storage import payload_sha256, read_ledger


def _load_json(path: Path, description: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise DataValidationError(f"invalid {description}: {path}") from error
    if not isinstance(value, dict):
        raise DataValidationError(f"invalid {description}: {path}")
    return value


def _ledgers(root: Path) -> dict[str, pd.DataFrame]:
    return {
        name: read_ledger(root / f"{name}.parquet")
        for name in ("positions", "equity_curve", "trades")
    }


def _row_hash(rows: pd.DataFrame) -> str:
    return payload_sha256(json.loads(rows.to_json(orient="records", double_precision=15)))


def session_hashes(root: Path, run_id: str) -> dict[str, str]:
    return {
        name: _row_hash(frame.loc[frame["run_id"].eq(run_id)] if not frame.empty else frame)
        for name, frame in _ledgers(root).items()
    }


def validate_account_history(root: Path, cutoff: str) -> None:
    """Check all preceding receipts against a single read of each locked ledger."""
    commits: dict[str, object] = {}
    for session in (root / "sessions").glob("*"):
        if not session.is_dir() or session.name >= cutoff:
            continue
        pending = session / "pending.json"
        intent = _load_json(pending, "paper session")
        if intent.get("as_of") != session.name or not intent.get("run_id"):
            raise DataValidationError("invalid paper session identity")
        commit_path = pending.with_name("commit.json")
        if not commit_path.exists():
            raise DataValidationError(f"uncommitted paper session: {intent['as_of']}")
        commit = _load_json(commit_path, "paper commit")
        run_id = str(intent["run_id"])
        if run_id in commits or any(commit.get(key) != value for key, value in intent.items()):
            raise DataValidationError("paper committed ledger content mismatch")
        commits[run_id] = commit.get("ledger_hashes")
    ledgers = _ledgers(root)
    committed_runs = set(commits)
    if commits:
        empty = payload_sha256([])
        actual = {run: dict.fromkeys(ledgers, empty) for run in commits}
        for name, frame in ledgers.items():
            if frame.empty:
                continue
            selected = frame.loc[frame["run_id"].isin(committed_runs)]
            for key, rows in selected.groupby("run_id", sort=False, observed=True):
                actual[str(key)][name] = _row_hash(rows)
        if commits != actual:
            raise DataValidationError("paper committed ledger content mismatch")
    trades = ledgers["trades"]
    legacy_runs = set(trades["run_id"].astype(str)) if not trades.empty else set()
    for name in ("positions", "equity_curve"):
        frame = ledgers[name]
        if frame.empty:
            continue
        runs = set(frame.loc[frame["as_of"].astype(str) < cutoff, "run_id"].astype(str))
        if runs - committed_runs - legacy_runs:
            raise DataValidationError("uncommitted legacy paper session requires recovery")
