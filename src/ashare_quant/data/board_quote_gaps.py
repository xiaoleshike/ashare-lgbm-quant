"""Incomplete board quotes and rankings: diagnostic HTTP evidence, never a complete day."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

from ashare_quant.data.board_feeds import (
    DC_RANKINGS,
    MAX_PAGES,
    RankingAnomalyError,
    _slice,
    validate_board_slice,
)
from ashare_quant.data.datasets import DatasetSpec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.research_transport import _MAX_BYTES, QuotePage, decode_response
from ashare_quant.utils.manifest import atomic_write_json, file_sha256

QUOTES = frozenset({"dc_daily", "ts_daily", "tdx_daily"})
RANKINGS = frozenset({"dc_hot", "ths_hot"})


def quote_difference(
    spec: DatasetSpec, day: str, quotes: pd.DataFrame, directory: pd.DataFrame
) -> dict[str, Any] | None:
    """Classify only validated, overlapping day slices, never a foreign universe."""
    validate_board_slice(spec, day, quotes)
    expected, actual = set(directory.ts_code), set(quotes.ts_code)
    if not actual.intersection(expected) or actual == expected:
        return None
    if actual < expected:
        return {"contract": "board_quote_gap_v1", "missing_codes": sorted(expected - actual)}
    if spec.name == "dc_daily":
        return {
            "contract": "board_directory_conflict_v1",
            "missing_codes": sorted(expected - actual),
            "extra_codes": sorted(actual - expected),
        }
    return None


class _Replay:
    def __init__(self, pages: list[QuotePage]) -> None:
        self.pages = pages
        self.position = 0

    def query(self, endpoint: str, **params: object) -> pd.DataFrame:
        if self.position >= len(self.pages):
            raise DataValidationError(f"{endpoint} missing terminal quote page")
        recorded, raw = self.pages[self.position]
        if recorded != params or any(type(recorded.get(k)) is not int for k in ("limit", "offset")):
            raise DataValidationError(f"{endpoint} incomplete or inconsistent quote pages")
        self.position += 1
        frame = decode_response(raw)
        if endpoint == "dc_hot" and not {"rank", "data_type"}.issubset(frame):
            raise DataValidationError("unverified ranking schema")
        return frame


def _verify_empty_pair(pages: list[QuotePage]) -> None:
    """Both requests replayed as empty. Require explicit, independent terminal envelopes."""
    if len(pages) != len(DC_RANKINGS):
        raise DataValidationError("expected one terminal response per dc_hot ranking")
    ids: set[str] = set()
    schema = None
    for _, raw in pages:
        # _Replay already checked the request, duplicate JSON keys, table and pagination.
        payload = json.loads(raw)
        data = payload["data"]
        request_id = payload.get("request_id")
        fields = data["fields"]
        if (
            not isinstance(request_id, str)
            or not request_id.strip()
            or request_id.strip() in ids
            or data.get("has_more") is not False
            or type(data.get("count")) is not int
            or data["count"] != 0
            or data["items"]
            or "rank_time" not in fields
            or "request_hot_type" in fields
            or (schema is not None and fields != schema)
        ):
            raise DataValidationError("unverified empty dc_hot pair")
        ids.add(request_id.strip())
        schema = fields


def _replay_rankings(
    replay: _Replay, spec: DatasetSpec, day: str, size: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rankings = {}
    kinds = DC_RANKINGS if spec.name == "dc_hot" else ("",)
    for index, kind in enumerate(kinds):
        try:
            filters = {"hot_type": kind} if kind else {}
            rankings[kind] = _slice(replay, spec, day, size, **filters)
        except RankingAnomalyError as exc:
            # Live requests stop on the first duplicate page. Do not claim to
            # have seen or validated any subsequent leaderboard.
            frame = exc.observed
            details: dict[str, Any] = {
                "contract": "board_ranking_duplicate_v1",
                "observed_rows": len(frame),
                "distinct_codes": frame.ts_code.nunique(),
                "duplicate_codes": sorted(set(frame.ts_code[frame.ts_code.duplicated()])),
            }
            if kind:
                details.update(
                    ranking=kind,
                    previous_ranking_rows={k: len(v) for k, v in rankings.items()},
                    not_requested_rankings=list(kinds[index + 1 :]),
                )
            return frame, details
    missing = [k for k, part in rankings.items() if part.empty]
    if spec.name == "dc_hot" and len(missing) == len(DC_RANKINGS):
        _verify_empty_pair(replay.pages)
        return pd.DataFrame(), {
            "contract": "board_ranking_empty_v1",
            "expected": len(rankings),
            "received": 0,
            "observed_rows": 0,
            "missing_rankings": missing,
        }
    if spec.name != "dc_hot" or len(missing) != 1:
        raise DataValidationError("expected incomplete rankings")
    frame = next(part for part in rankings.values() if not part.empty)
    return frame, {
        "contract": "board_ranking_gap_v1",
        "expected": len(rankings),
        "received": len(rankings) - len(missing),
        "observed_rows": len(frame),
        "missing_rankings": missing,
    }


def _record(
    spec: DatasetSpec,
    day: str,
    directory: pd.DataFrame | None,
    directory_hash: str | None,
    pages: list[QuotePage],
    original: pd.DataFrame | None = None,
) -> dict[str, Any]:
    size = pages[0][0].get("limit") if pages else None
    if type(size) is not int or not 0 < size <= (spec.response_row_limit or 6000):
        raise DataValidationError("missing or invalid raw quote limit")
    replay = _Replay(pages)
    details: dict[str, Any]
    if spec.name in RANKINGS:
        frame, details = _replay_rankings(replay, spec, day, size)
    else:
        if directory is None or not directory_hash:
            raise DataValidationError("missing quote directory binding")
        frame = _slice(replay, spec, day, size)
        difference = quote_difference(spec, day, frame, directory)
        if not difference:
            raise DataValidationError("expected incomplete board quotes")
        details = {
            **difference,
            "directory_sha256": directory_hash,
            "expected": len(directory),
            "received": len(frame),
        }
    if replay.position != len(pages) or (original is not None and not original.equals(frame)):
        raise DataValidationError("board gap evidence mismatch")
    return {
        **details,
        "status": "INCOMPLETE",
        "dataset": spec.name,
        "trade_date": day,
        "pages": [
            {"params": params, "sha256": hashlib.sha256(raw).hexdigest()} for params, raw in pages
        ],
    }


def _verify(
    folder: Path,
    spec: DatasetSpec,
    day: str,
    directory: pd.DataFrame | None,
    directory_hash: str | None,
) -> dict[str, Any]:
    marker = folder / "manifest.json"
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
        or file_sha256(marker) != folder.name
    ):
        raise DataValidationError("damaged quote quarantine")
    manifest = json.loads(marker.read_bytes())
    entries = manifest.get("pages") if isinstance(manifest, dict) else None
    if (
        not isinstance(entries, list)
        or not 1 <= len(entries) <= (MAX_PAGES + 1 if spec.name == "dc_hot" else MAX_PAGES)
        or any(not isinstance(e, dict) or not isinstance(e.get("params"), dict) for e in entries)
    ):
        raise DataValidationError("invalid quote page count")
    paths = [folder / f"page-{i:03}.json" for i in range(len(entries))]
    if set(folder.iterdir()) != {marker, *paths}:
        raise DataValidationError("invalid quote inventory")
    pages = []
    for entry, path in zip(entries, paths, strict=True):
        if path.stat().st_size > _MAX_BYTES:
            raise DataValidationError("oversized quote page")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
            raise DataValidationError("damaged quote page")
        pages.append((entry["params"], raw))
    record = _record(spec, day, directory, directory_hash, pages)
    if record != manifest:
        raise DataValidationError("inconsistent quote quarantine")
    return {k: v for k, v in record.items() if k != "pages"} | {"capture_id": folder.name}


def board_gap(
    parent: Path,
    spec: DatasetSpec,
    day: str,
    directory: pd.DataFrame | None,
    directory_hash: str | None,
    *,
    capture: tuple[list[QuotePage], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Stage and verify one capture or strictly replay the one already present."""
    if spec.name not in QUOTES | RANKINGS or parent.resolve() != parent.absolute():
        raise DataValidationError("invalid quote quarantine path or dataset")
    if capture is not None:
        pages, original = capture
        record = _record(spec, day, directory, directory_hash, pages, original)
        parent.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent.parent) as tmp:
            bundle = Path(tmp) / "bundle"
            bundle.mkdir()
            stage = bundle / "capture"
            stage.mkdir()
            for i, (_, raw) in enumerate(pages):
                (stage / f"page-{i:03}.json").write_bytes(raw)
            marker = stage / "manifest.json"
            atomic_write_json(marker, record)
            child = stage.rename(stage.with_name(hashlib.sha256(marker.read_bytes()).hexdigest()))
            result = _verify(child, spec, day, directory, directory_hash)
            bundle.rename(parent)
            return result
    entries = list(parent.iterdir())
    if len(entries) != 1:
        raise DataValidationError("missing or ambiguous quote quarantine")
    return _verify(entries[0], spec, day, directory, directory_hash)
