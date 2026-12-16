"""Explicit migration of one verified pool review across comparison prompt versions."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.utils.manifest import atomic_write_json

from .api import Payload, Receipt, request_body, screen_id
from .budget import estimate
from .contract import validate_first
from .evidence import Evidence


def _require(valid: bool) -> None:
    if not valid:
        raise DataValidationError("invalid screening recovery source")


def _read(path: Path, root: Path) -> Payload:
    _require(path.resolve() == root.resolve() / path.relative_to(root) and path.is_file())
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise DataValidationError("invalid recovery record")
    return data


def _review(settings: AppSettings, batch: Evidence, source: str) -> tuple[Payload, Receipt]:
    options = settings.research.screening
    original = options.model_copy(update={"prompt_version": "screen-v1"})
    _require(options.prompt_version == "screen-v2" and screen_id(original, batch) == source)
    base = settings.paths.runs
    parent = base / "ai_screening" / batch.as_of / source
    _require(not (settings.paths.reports / "ai_screening" / batch.as_of / source).exists())
    _require(Evidence.model_validate(_read(parent / "batch.json", base)) == batch)
    one, two = (_read(parent / f"step_{n}.json", base) for n in (1, 2))
    _require(one["status"] == "COMPLETE" and two["status"] == "INVALID")
    ledger = base / "ai_screening" / "budget.sqlite3"
    _require(ledger.is_file() and ledger.resolve() == base.resolve() / ledger.relative_to(base))
    try:
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for step in (one, two):
                key = step["request_id"]
                _require(isinstance(key, str) and re.fullmatch("[0-9a-f]{32}", key) is not None)
                _require(_read(parent / f"attempt_{key}.json", base) == step)
                rows = db.execute(
                    "SELECT paid FROM requests WHERE request_id IN (?,?) AND state='settled'",
                    (key + "-0", key + "-1"),
                ).fetchall()
                _require(rows == [(step["micro_usd"],)])
    except sqlite3.Error:
        raise DataValidationError("screening reconciliation unavailable") from None
    receipt = Receipt.model_validate(one["receipt"])
    first = request_body(original, batch)
    receipt.verify(first)
    _require(first == request_body(options, batch))
    _require(
        receipt.request_id in {one["request_id"] + "-0", one["request_id"] + "-1"}
        and receipt.micro_usd == one["micro_usd"]
        and receipt.reply.response_id == one["response_id"]
    )
    _require(one["binding"] == canonical_payload_hash([first, None]))
    _require(one["digest"] == canonical_payload_hash(receipt.model_dump()))
    _require(bool(validate_first(batch, receipt.reply.data)))
    old_second = request_body(original, batch, receipt.reply.data)
    _require(two["binding"] == canonical_payload_hash([old_second, receipt.model_dump()]))
    return {
        **one,
        "reused_from": source,
        "prior_failure_hash": canonical_payload_hash(two),
    }, receipt


def preview_recovery(settings: AppSettings, batch: Evidence, source: str) -> Payload:
    _, receipt = _review(settings, batch, source)
    options = settings.research.screening
    body = request_body(options, batch, receipt.reply.data)
    return {
        "status": "RECOVERY_PREVIEW",
        "screen_id": screen_id(options, batch),
        "reused_from": source,
        "review_count": len(receipt.reply.data["reviews"]),
        "comparison_count": len(json.loads(body["input"])["facts"]),
        "second_reserve_micro_usd": estimate(body),
        "expires_at": batch.expires_at,
    }


def import_review(settings: AppSettings, batch: Evidence, work: Path, source: str) -> None:
    """Called under the new job lock. Never update the source, retry it, or overwrite a step."""
    _require(settings.research.screening.mode == "manual")
    checkpoint, _ = _review(settings, batch, source)
    target = work / "step_1.json"
    if target.exists():
        _require(_read(target, settings.paths.runs) == checkpoint)
        return
    _require(not (work / "step_2.json").exists())
    atomic_write_json(target, checkpoint)
