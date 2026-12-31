"""Offline, per-leaderboard research views. These are never daily feature inputs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

from ashare_quant.config import AppSettings
from ashare_quant.data.board_feeds import DC_RANKINGS, _validate_page, validate_board_slice
from ashare_quant.data.board_quote_gaps import RANKINGS, board_gap
from ashare_quant.data.datasets import DatasetSpec, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.ranking_time import SHANGHAI, local_cutoff, time_exclusion
from ashare_quant.data.research_feeds import checked_days
from ashare_quant.data.research_transport import (
    BoardBackfillTransport,
    capture_quote_pages,
    decode_response,
)
from ashare_quant.data.source_policy import require_active_datasets
from ashare_quant.utils.manifest import atomic_write_json, file_sha256

CONTRACT = "board_ranking_observations_v1"
SECTION = "board_ranking_section_v1"
_MAX_PAGES = 8


@dataclass(frozen=True)
class RankingStudy:
    """One request kind, never the union of unrelated lists or different times."""

    identity: dict[str, Any]
    observations: pd.DataFrame
    section: pd.DataFrame


def _scope(dataset: str, day: str) -> tuple[DatasetSpec, tuple[str, ...]]:
    checked_days(day, day)
    if dataset not in RANKINGS:
        raise DataValidationError("unsupported ranking source")
    spec = get_dataset_spec(dataset)
    return spec, DC_RANKINGS if dataset == "dc_hot" else (str(spec.params["market"]),)


def _study(
    spec: DatasetSpec,
    day: str,
    kind: str,
    parent: str,
    observations: pd.DataFrame,
    received: datetime | None,
    cutoff: datetime,
    depth: int,
    *,
    requested: bool = True,
) -> RankingStudy:
    local = local_cutoff(day, cutoff)
    if type(depth) is not int or depth < 1:
        raise DataValidationError("positive predeclared ranking depth required")
    identity = {
        "contract": SECTION,
        "dataset": spec.name,
        "trade_date": day,
        "market": spec.params["market"],
        "kind": kind,
        "source_sha256": parent,
        "cutoff": local.isoformat(),
        "depth": depth,
        "model_authorized": False,
        "received_at": received.isoformat() if received else None,
        "publication_time": None,
        "selected_rank_time": None,
        "status": "NOT_REQUESTED" if not requested else "EMPTY",
    }
    obs = observations.reset_index(drop=True)
    if obs.empty:
        return RankingStudy(identity, obs, obs.copy())
    identity["status"] = "NO_ELIGIBLE_SECTION"
    if "rank_time" not in obs:
        obs["rank_time"] = None
    if not obs.data_type.isin([spec.params["market"], kind]).all():
        raise DataValidationError("ranking market mismatch")
    obs["time_exclusion"] = None
    obs["quality_exclusion"] = None
    # Always label the full time group. Never drop duplicate codes, repair
    # rank gaps or select each security's most recent observation.
    eligible: list[str] = []
    for stamp, part in obs.groupby("rank_time", dropna=False, sort=False):
        reason = time_exclusion(day, stamp, received, local)
        ranks = pd.to_numeric(part["rank"])
        quality = None
        if part.ts_code.duplicated().any() or ranks.duplicated().any():
            quality = "CONFLICT"
        elif len(part) != depth or set(ranks) != set(range(1, depth + 1)):
            quality = "RANK_COVERAGE"
        obs.loc[part.index, "time_exclusion"] = reason
        obs.loc[part.index, "quality_exclusion"] = quality
        if reason is None and quality is None:
            eligible.append(str(stamp))
    section = obs.iloc[:0].copy()
    if eligible:
        stamp = max(eligible)
        identity.update(status="RESEARCH_ONLY", selected_rank_time=stamp)
        section = obs.loc[obs.rank_time.eq(stamp)].sort_values("rank", key=pd.to_numeric)
    return RankingStudy(identity, obs, section.reset_index(drop=True))


def _page(raw: bytes, digest: str, spec: DatasetSpec, day: str, kind: str) -> pd.DataFrame:
    if hashlib.sha256(raw).hexdigest() != digest:
        raise DataValidationError("damaged ranking page")
    frame = decode_response(raw, preserve_scalars=True)
    if not {"ts_code", "trade_date", "data_type", "rank"}.issubset(frame) or {
        "request_hot_type",
        "page_sha256",
        "page_row",
        "time_exclusion",
        "quality_exclusion",
    }.intersection(frame):
        raise DataValidationError("invalid ranking columns")
    if spec.name == "dc_hot":
        frame["request_hot_type"] = kind
    if len(frame):
        _validate_page(spec, day, frame)
        if not frame.data_type.isin([spec.params["market"], kind]).all():
            raise DataValidationError("ranking market mismatch")
    return frame.assign(page_sha256=digest, page_row=range(len(frame)))


def historical_rankings(
    root: Path, dataset: str, day: str, *, cutoff: datetime, depth: int
) -> list[RankingStudy]:
    """Replay old slices and quarantines. No contemporaneous receipt exists in either."""
    spec, kinds = _scope(dataset, day)
    checkpoint = root / ".board-checkpoints" / dataset / day
    gap = root / "_quarantine" / dataset / day
    parts: dict[str, list[pd.DataFrame]] = {}
    if any(
        p.resolve() != p.absolute()
        for p in (gap, checkpoint / "manifest.json", checkpoint / "slice.parquet")
    ):
        raise DataValidationError("redirected ranking evidence")
    if checkpoint.exists() and not gap.exists():
        path = checkpoint / "slice.parquet"
        marker = checkpoint / "manifest.json"
        content = marker.read_bytes()
        parent = hashlib.sha256(content).hexdigest()
        digest = file_sha256(path)
        if not digest or json.loads(content) != {
            "contract": "board_slice_v1",
            "dataset": dataset,
            "day": day,
            "params": spec.params,
            "directory_sha256": None,
            "sha256": digest,
        }:
            raise DataValidationError("damaged ranking checkpoint")
        frame = pd.read_parquet(path)
        validate_board_slice(spec, day, frame)
        for kind in kinds:
            parts[kind] = [
                frame.loc[frame.request_hot_type == kind] if dataset == "dc_hot" else frame
            ]
    elif gap.exists() and not checkpoint.exists():
        receipt = board_gap(gap, spec, day, None, None)
        parent = receipt["capture_id"]
        base = gap / parent
        for i, entry in enumerate(json.loads((base / "manifest.json").read_bytes())["pages"]):
            kind = entry["params"].get("hot_type", kinds[0])
            raw = (base / f"page-{i:03}.json").read_bytes()
            parts.setdefault(kind, []).append(_page(raw, entry["sha256"], spec, day, kind))
    else:
        raise DataValidationError("missing or ambiguous ranking evidence")
    return [
        _study(
            spec,
            day,
            kind,
            parent,
            pd.concat(parts[kind]) if kind in parts else pd.DataFrame(),
            None,
            cutoff,
            depth,
            requested=kind in parts,
        )
        for kind in kinds
    ]


def _request(spec: DatasetSpec, kind: str, day: str, page: int) -> dict[str, str | int]:
    size = spec.response_row_limit
    assert size
    params: dict[str, str | int] = {
        "trade_date": day,
        "market": str(spec.params["market"]),
        "is_new": "N",
        "limit": size,
        "offset": page * size,
    }
    if spec.name == "dc_hot":
        params["hot_type"] = kind
    return params


def _read_capture(path: Path, digest: str) -> tuple[dict[str, Any], pd.DataFrame]:
    marker = path / "manifest.json"
    if path.resolve() != path.absolute() or marker.is_symlink() or not marker.is_file():
        raise DataValidationError("invalid ranking manifest path")
    content = marker.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise DataValidationError("ranking manifest mismatch")
    meta = json.loads(content)
    if (
        not isinstance(meta, dict)
        or set(meta) != {"contract", "dataset", "trade_date", "kind", "received_at", "pages"}
        or meta["contract"] != CONTRACT
        or not isinstance(meta["pages"], list)
        or not 1 <= len(meta["pages"]) <= _MAX_PAGES
    ):
        raise DataValidationError("invalid ranking contract or pages")
    spec, kinds = _scope(meta["dataset"], meta["trade_date"])
    kind = meta["kind"]
    if kind not in kinds or datetime.fromisoformat(meta["received_at"]).utcoffset() is None:
        raise DataValidationError("invalid ranking identity")
    files = [path / f"page-{i:03}.json" for i in range(len(meta["pages"]))]
    if set(path.iterdir()) != {marker, *files} or any(f.is_symlink() for f in path.iterdir()):
        raise DataValidationError("ranking inventory mismatch")
    frames: list[pd.DataFrame] = []
    for i, file in enumerate(files):
        entry = meta["pages"][i]
        params = _request(spec, kind, meta["trade_date"], i)
        if (
            not isinstance(entry, dict)
            or set(entry) != {"params", "sha256"}
            or params != entry["params"]
            or any(type(entry["params"][key]) is not int for key in ("limit", "offset"))
        ):
            raise DataValidationError("ranking request mismatch")
        raw = file.read_bytes()
        frame = _page(raw, entry["sha256"], spec, meta["trade_date"], kind)
        more = i < len(files) - 1
        if (
            json.loads(raw)["data"].get("has_more") is not more
            or "rank_time" not in frame
            or (frames and not frame.columns.equals(frames[0].columns))
            or (more and len(frame) != params["limit"])
            or len(frame) > int(params["limit"])
        ):
            raise DataValidationError("unverified ranking continuation or schema")
        frames.append(frame)
    return meta, pd.concat(frames, ignore_index=True)


def capture_ranking(
    settings: AppSettings,
    output: Path,
    dataset: str,
    day: str,
    kind: str,
    *,
    allow_network: bool = False,
) -> Path:
    """Opt-in, one dated list via BoardBackfillTransport, outside the daily store."""
    root = output.resolve()
    if allow_network is not True or root != output.absolute():
        raise DataValidationError("require explicit network opt-in and unredirected output")
    require_active_datasets((dataset,))
    paths = settings.paths
    for protected in (
        paths.raw_data,
        paths.parquet_store,
        paths.processed_data,
        paths.models,
        paths.runs,
        paths.paper_trading,
    ):
        base = protected.resolve()
        if root.is_relative_to(base) or base.is_relative_to(root):
            raise DataValidationError("ranking capture requires an isolated output directory")
    spec, kinds = _scope(dataset, day)
    if kind not in kinds:
        raise DataValidationError("invalid ranking kind")
    client = DataIngestionService(settings, api_factory=BoardBackfillTransport)._get_client()
    with capture_quote_pages(dataset) as pages:
        for i in range(_MAX_PAGES):
            frame = client.query(dataset, **_request(spec, kind, day, i))
            if len(pages) != i + 1:
                raise DataValidationError("missing HTTPS ranking bytes")
            if frame.attrs.get("has_more") and len(frame) != spec.response_row_limit:
                raise DataValidationError("incomplete ranking page")
            if frame.attrs.get("has_more") is not True:
                break
        else:
            raise DataValidationError("ranking request budget exhausted")
        received = datetime.now(SHANGHAI)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        entries = []
        for i, (params, raw) in enumerate(pages):
            (stage / f"page-{i:03}.json").write_bytes(raw)
            entries.append({"params": params, "sha256": hashlib.sha256(raw).hexdigest()})
        marker = stage / "manifest.json"
        atomic_write_json(
            marker,
            {
                "contract": CONTRACT,
                "dataset": dataset,
                "trade_date": day,
                "kind": kind,
                "received_at": received.isoformat(),
                "pages": entries,
            },
        )
        digest = hashlib.sha256(marker.read_bytes()).hexdigest()
        _read_capture(stage, digest)
        target = output / digest
        if target.exists():
            _read_capture(target, digest)
            return target
        return stage.rename(target)


def research_section(
    path: Path, manifest_sha256: str, *, cutoff: datetime, depth: int
) -> RankingStudy:
    """Reconstruct from one explicitly pinned capture, never a latest or modified-time search."""
    meta, observations = _read_capture(path, manifest_sha256)
    require_active_datasets((meta["dataset"],))
    return _study(
        get_dataset_spec(meta["dataset"]),
        meta["trade_date"],
        meta["kind"],
        manifest_sha256,
        observations,
        datetime.fromisoformat(meta["received_at"]),
        cutoff,
        depth,
    )
