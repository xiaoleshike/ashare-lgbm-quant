"""Commit visibility and read-back integrity for paper account sessions."""

from __future__ import annotations

import json
from pathlib import Path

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


def session_hashes(root: Path, run_id: str) -> dict[str, str]:
    hashes = {}
    for name in ("positions", "equity_curve", "trades"):
        frame = read_ledger(root / f"{name}.parquet")
        rows = frame.loc[frame["run_id"].eq(run_id)] if not frame.empty else frame
        hashes[name] = payload_sha256(
            json.loads(rows.to_json(orient="records", double_precision=15))
        )
    return hashes


def validate_account_history(root: Path, cutoff: str) -> None:
    committed_runs: set[str] = set()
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
        if any(commit.get(key) != value for key, value in intent.items()) or (
            commit.get("ledger_hashes") != session_hashes(root, run_id)
        ):
            raise DataValidationError("paper committed ledger content mismatch")
        committed_runs.add(run_id)
    trades = read_ledger(root / "trades.parquet")
    legacy_runs = set(trades["run_id"].astype(str)) if not trades.empty else set()
    for name in ("positions", "equity_curve"):
        frame = read_ledger(root / f"{name}.parquet")
        if frame.empty:
            continue
        runs = set(frame.loc[frame["as_of"].astype(str) < cutoff, "run_id"].astype(str))
        if runs - committed_runs - legacy_runs:
            raise DataValidationError("uncommitted legacy paper session requires recovery")
