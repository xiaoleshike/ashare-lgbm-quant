"""Immutable screening publications. Reproduce every delivered file on read."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from ashare_quant.config.settings import ScreeningSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.utils.manifest import atomic_write_json

from .api import Receipt, protocol, request_body, screen_id
from .contract import validate_first, validate_second
from .evidence import Evidence

type Payload = dict[str, Any]
type Documents = dict[str, Payload | str]
_FILES = {
    "batch.json",
    "reviews.json",
    "top5.json",
    "top5.md",
    "top5.html",
    "manifest.json",
    "round_1_request.json",
    "round_1_response.json",
    "round_2_request.json",
    "round_2_response.json",
}


def _check(condition: bool) -> None:
    if not condition:
        raise DataValidationError("SCREEN_REPORT_INVALID")


def _destination(root: Path, options: ScreeningSettings, batch: Evidence, identity: str) -> Path:
    _check(identity == screen_id(options, batch) and bool(re.fullmatch(r"[0-9]{8}", batch.as_of)))
    target = root.resolve() / "ai_screening" / batch.as_of / identity
    _check(target.resolve() == target)
    return target


def _bundle(
    options: ScreeningSettings, batch: Evidence, receipts: list[Receipt], completed: datetime
) -> tuple[Documents, Payload]:
    from .render import card_page, markdown

    published = datetime.fromisoformat(batch.published_at)
    expiry = datetime.fromisoformat(batch.expires_at)
    _check(
        all(t.utcoffset() is not None for t in (published, expiry, completed))
        and completed >= published
    )
    identity = screen_id(options, batch)
    files: Documents = {"batch.json": batch.model_dump(mode="json")}
    rounds = []
    previous = None
    first: Payload | None = None
    picks = []
    required = int(len(batch.codes) >= 5)
    for index, receipt in enumerate(receipts, 1):
        _check(index <= required)
        body = request_body(options, batch, first)
        receipt.verify(body)
        reply = receipt.reply
        if first is None:
            first = reply.data
            if validate_first(batch, first):
                required = 2
        else:
            _check(
                receipt.request_id != receipts[0].request_id
                and reply.response_id != receipts[0].reply.response_id
            )
            validate_second(batch, first, reply.data)
            picks = reply.data["picks"]
        response_hash = canonical_payload_hash(reply.model_dump(mode="json"))
        files[f"round_{index}_request.json"] = body
        files[f"round_{index}_response.json"] = {
            "previous_response_hash": previous,
            "receipt": receipt.model_dump(mode="json"),
        }
        rounds.append(
            {
                "request_id": receipt.request_id,
                "request_hash": receipt.request_hash,
                "previous_response_hash": previous,
                "response_hash": response_hash,
                "micro_usd": receipt.micro_usd,
                "elapsed_ms": receipt.elapsed_ms,
                **reply.model_dump(mode="json", exclude={"data"}),
            }
        )
        previous = response_hash
    _check(len(receipts) == required)
    status = "READY" if picks else "INSUFFICIENT"
    reviews = first["reviews"] if first is not None else []
    header = {
        "screen_id": identity,
        "status": "EXPIRED" if completed >= expiry else status,
        "completed_at": completed.isoformat(),
        "micro_usd": sum(r.micro_usd for r in receipts),
    }
    report = {**header, "batch": files["batch.json"], "reviews": reviews, "picks": picks}
    files["reviews.json"] = {"reviews": reviews}
    files["top5.json"] = report
    files["top5.md"] = markdown(report)
    if batch.local_review is not None:
        files["top5.html"] = card_page(report)
    manifest = {
        **header,
        "artifact_name": "daily_ai_screening",
        "schema_version": 2 if batch.local_review is not None else 1,
        "as_of": batch.as_of,
        "production_run_id": batch.run_id,
        "source_hashes": batch.source_hashes,
        "batch_hash": batch.digest,
        "protocol": protocol(options),
        "rounds": rounds,
    }
    return files, manifest


def _encoded(value: Payload | str) -> bytes:
    """Match atomic_write_json's wire format, rejecting duplicate keys and type coercions."""
    if isinstance(value, str):
        return value.encode("utf-8")
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _read(directory: Path, options: ScreeningSettings, batch: Evidence, now: datetime) -> Payload:
    # Never resolve arbitrary filenames supplied by a persisted manifest.
    _check(directory.is_dir() and not directory.is_symlink())
    children = list(directory.iterdir())
    _check(all(p.name in _FILES and not p.is_symlink() and p.is_file() for p in children))
    raw = {p.name: p.read_bytes() for p in children}
    completed = datetime.fromisoformat(json.loads(raw["manifest.json"])["completed_at"])
    _check(now.utcoffset() is not None and completed.utcoffset() is not None and now >= completed)
    receipts = [
        Receipt.model_validate(json.loads(raw[name])["receipt"])
        for name in ("round_1_response.json", "round_2_response.json")
        if name in raw
    ]
    files, manifest = _bundle(options, batch, receipts, completed)
    _check(raw.keys() == files.keys() | {"manifest.json"})
    manifest["output_hashes"] = {key: hashlib.sha256(raw[key]).hexdigest() for key in files}
    for key, value in {**files, "manifest.json": manifest}.items():
        _check(raw[key] == _encoded(value))
    report = files["top5.json"]
    if not isinstance(report, dict):
        raise DataValidationError("SCREEN_REPORT_INVALID")
    if now >= datetime.fromisoformat(batch.expires_at):
        report["status"] = "EXPIRED"
    return report


def read_report(
    reports_root: Path, options: ScreeningSettings, batch: Evidence, identity: str, now: datetime
) -> Payload:
    """Read an explicitly identified publication against the caller's revalidated release."""
    try:
        directory = _destination(reports_root, options, batch, identity)
        return _read(directory, options, batch, now)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
        raise DataValidationError("SCREEN_REPORT_INVALID") from None


def publish(
    reports_root: Path,
    options: ScreeningSettings,
    batch: Evidence,
    receipts: list[Receipt],
    completed: datetime,
) -> Payload:
    """Publish with manifest last while the caller owns the job and production locks."""
    target = _destination(reports_root, options, batch, screen_id(options, batch))
    if target.exists():
        raise DataValidationError("SCREEN_ALREADY_PUBLISHED")
    files, manifest = _bundle(options, batch, receipts, completed)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.") as temp:
        stage = Path(temp)
        for name, value in files.items():
            if isinstance(value, str):
                (stage / name).write_text(value, encoding="utf-8")
            else:
                atomic_write_json(stage / name, value)
        manifest["output_hashes"] = {key: file_sha256(stage / key) for key in files}
        atomic_write_json(stage / "manifest.json", manifest)
        reread = _read(stage, options, batch, completed)
        stage.rename(target)
    return reread
