"""Read explicit, cutoff-bound human reviews of frozen CNINFO documents locally.

The acquisition contract alone supplies neither first availability nor economic
classification. Neither provider text nor a review can create a trading rule.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import Field

from ashare_quant.backtest.continuous_source import file_hash, payload_hash, read_json
from ashare_quant.data.announcement_sources import CONTRACT, validate_announcement_source
from ashare_quant.data.economic_event_sources import records
from ashare_quant.data.economic_events import StrictRecord
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration.daily import MARKET_CLOSE_TIME, SHANGHAI_TIMEZONE

from .enrichment import _date

type _Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_RISKS = {
    "earnings": "业绩风险",
    "unlock": "限售解禁",
    "sale": "股东减持",
    "material": "重大风险",
}
_UNKNOWN = "公告覆盖未知，未取得当日受控复核记录"


class _Finding(StrictRecord):
    row_sha256: _Hash
    document_sha256: _Hash
    page: int = Field(ge=1)
    decision: Literal["earnings", "unlock", "sale", "material", "not_relevant", "withdrawn"]
    replaces: _Hash | None


class AnnouncementReview(StrictRecord):
    """One operator-reviewed acquisition and every row in its exact query."""

    contract: Literal["screening_announcement_review_v1"]
    ts_code: str
    as_of: str
    source: str
    manifest_sha256: _Hash
    first_available_at: str
    reviewed_at: str
    reviewed_by: str
    findings: list[_Finding] = Field(max_length=30)


def _require(ok: bool) -> None:
    if not ok:
        raise DataValidationError("invalid screening announcement evidence")


def _instant(iso: str) -> datetime:
    when = datetime.fromisoformat(iso)
    _require(when.utcoffset() is not None)
    return when.astimezone(SHANGHAI_TIMEZONE)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    _require(len(result) == len(pairs))
    return result


def _source(root: Path, review: AnnouncementReview) -> tuple[dict[str, Any], pd.DataFrame]:
    rel = Path(review.source)
    _require(not rel.is_absolute() and ".." not in rel.parts)
    source = root / rel
    _require(source.resolve() == source and source != root)
    manifest = source / "manifest.json"
    _require(
        manifest.is_file()
        and not manifest.is_symlink()
        and file_hash(manifest) == review.manifest_sha256
    )
    header = read_json(manifest)
    _require(header["logical_identity"]["contract"] == CONTRACT)
    # The shared validator follows the discovery locator recursively. Confine both
    # package roots before it opens any parent. Reject redirected child files too.
    parent = header["locators"]["parent"]
    packages = [source]
    if parent is not None:
        path = Path(parent)
        _require(path.resolve() == path and path.is_relative_to(root) and path != root)
        packages.append(path)
    for package in packages:
        _require(
            re.fullmatch(r"official_announcement_source_[0-9a-f]{24}", package.name) is not None
        )
        _require(not any(p.is_symlink() for p in package.rglob("*")))
    checked = validate_announcement_source(source)
    _require(checked == header and file_hash(manifest) == review.manifest_sha256)

    def child(name: str) -> bytes:
        raw = (source / name).read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == checked["artifact_hashes"][name])
        return raw

    summary = json.loads(child("acquisition_summary.json"))
    query = json.loads(child("worklist.json"))["query"]
    _require(
        summary["discovery_status"] == "COMPLETE"
        and summary["identity_conflict"] is False
        and query["ts_code"] == review.ts_code
        and query["end_date"] == review.as_of
        and not query["keyword"]
        and not query["category"]
    )
    catalog = pd.read_parquet(io.BytesIO(child("announcement_catalog.parquet")))
    if not catalog.empty:
        _require(summary["acquisition_status"] == "COMPLETE")
        inventory = json.loads(child("document_inventory.json"))["documents"]
        pages = {doc["announcement_id"]: doc["inspection"]["total_pages"] for doc in inventory}
        _require(set(pages) == set(catalog.announcement_id))
        catalog["pages"] = catalog.announcement_id.map(pages)
    return query, catalog


def _summary(root: Path, path: Path, code: str, as_of: str, cutoff: datetime) -> str:
    _require(path.resolve() == path and path.is_file())
    review = AnnouncementReview.model_validate(
        json.loads(path.read_bytes(), object_pairs_hook=_object)
    )
    available = _instant(review.first_available_at)
    _require(
        review.ts_code == code
        and review.as_of == as_of
        and bool(review.reviewed_by.strip())
        and available.date() == cutoff.date()
        and available <= _instant(review.reviewed_at) <= cutoff
    )
    query, catalog = _source(root, review)
    if catalog.empty:
        return "公告覆盖未知，巨潮本次查询返回零条"
    rows = {r["raw_row_hash"]: r for r in records(catalog)}
    items = {item.row_sha256: item for item in review.findings}
    _require(len(items) == len(review.findings) == len(catalog) and rows.keys() == items.keys())
    superseded: set[str] = set()
    for key, item in items.items():
        row = rows[key]
        published = _instant(row["announcement_timestamp"])
        _require(
            row["canonical_ts_code"] == code
            and published <= available
            and item.document_sha256 == row["document_sha256"]
            and item.page <= row["pages"]
        )
        if item.replaces is None:
            _require(item.decision != "withdrawn")
        else:
            previous = item.replaces
            _require(
                previous in rows
                and previous not in superseded
                and _instant(rows[previous]["announcement_timestamp"]) < published
                and items[previous].decision != "withdrawn"
            )
            superseded.add(previous)

    risks = []
    for key in sorted(items.keys() - superseded):
        finding = items[key]
        if finding.decision in _RISKS:
            risks.append(
                f"{_RISKS[finding.decision]}（{rows[key]['announcement_date']}，"
                f"原文 {finding.document_sha256[:12]} 第 {finding.page} 页）"
            )
    status = "人工核实" + "、".join(risks) if risks else "该查询范围内未发现相关项"
    ref = payload_hash(review.model_dump(exclude={"source"}))
    return (
        f"巨潮查询期 {query['start_date']} 至 {as_of}，采集包当日 {available:%H:%M:%S} 可得，"
        f"查询及人工复核覆盖 {len(rows)}/{len(rows)} 份，含更正或撤销 {len(superseded)} 份。"
        f"{status}。复核 {ref}。其他时段待核实"
    )


def collect_announcements(reports_root: Path, as_of: str, codes: tuple[str, ...]) -> dict[str, str]:
    """Project reviewed local evidence only. Invalid input cannot signal a clean bill."""
    cutoff = datetime.combine(_date(as_of), MARKET_CLOSE_TIME, SHANGHAI_TIMEZONE)
    root = reports_root.resolve() / "official_announcements"
    result = {}
    for code in codes:
        _require(re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", code) is not None)
        path = root / "screening" / as_of / f"{code}.json"
        try:
            result[code] = _summary(root, path, code, as_of, cutoff) if path.exists() else _UNKNOWN
        except (
            DataValidationError,
            ValueError,
            OSError,
            TypeError,
            LookupError,
            RuntimeError,
            OverflowError,
            AttributeError,
        ):
            result[code] = "公告覆盖未知，来源、时点或复核记录未通过校验"
    return result
