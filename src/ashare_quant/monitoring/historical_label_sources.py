"""Pinned inputs for a retrospective H60 comparison, never a live label source."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import (
    SecurityIdentityResolver,
    canonicalize_security_datasets,
)
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.features import adjustments as adj
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring.performance_observation.admission import recorded_reviews
from ashare_quant.monitoring.performance_observation.storage import read_observation_artifact
from ashare_quant.orchestration.lock import production_runs_root
from ashare_quant.orchestration.publication import validate_production_publication
from ashare_quant.utils.manifest import config_hash

type Record = dict[str, Any]
type Frames = dict[str, pd.DataFrame]
TAIL = "cutoff_quotes.parquet"
HORIZON = 60


@dataclass(frozen=True)
class LabelPins:
    as_of: str
    run_id: str
    receipt_sha256: str
    observation_manifest_sha256: str
    release_version: str


@dataclass(frozen=True)
class FrozenInputs:
    keys: pd.DataFrame
    frames: Frames
    revised_factors: pd.DataFrame
    tail: pd.DataFrame
    provenance: Record


def require(condition: object, message: str) -> None:
    if not condition:
        raise DataValidationError(f"HISTORICAL_LABEL: {message}")


def _release(
    settings: AppSettings, pins: LabelPins, digest: str, resolver: SecurityIdentityResolver
) -> tuple[adj.Release, Record]:
    paths = settings.paths
    day = pins.as_of
    summary = validate_production_publication(
        reports_root=paths.reports,
        runs_root=production_runs_root(paths.paper_trading),
        as_of=day,
        expected_run_id=pins.run_id,
    )
    path = paths.reports / day / "closed_loop" / summary["run_id"] / "manifest.json"
    require(file_sha256(path) == pins.receipt_sha256, "receipt pin mismatch")
    receipt = adj.document(path)
    (stage,) = [s for s in receipt["stages"] if s["name"] == "features_build"]
    feature = stage["metrics"]["artifact_manifest"]
    require(
        stage["status"] == "success"
        and feature["config_hash"] == digest
        and feature["requested_start_date"] == feature["requested_end_date"] == day,
        "expected a sealed single-session feature build",
    )
    # Resolve the exact version in the closed-loop receipt, not today's active pointer.
    proof = dict(feature["feature_adjustment"])
    require(
        proof.pop("digest", None) == adj.digest(proof)
        and proof["version"] == pins.release_version
        and proof["start"] == proof["end"] == day
        and day in proof["probed"]
        and set(proof["observed"]) == {day}
        and "close_permit" not in proof,
        "sealed feature version mismatch",
    )
    versions = paths.processed_data / adj.ROOT / "versions"
    require(
        versions.resolve() == paths.processed_data.resolve() / adj.ROOT / "versions",
        "redirected releases",
    )
    release = adj.load_version(versions / pins.release_version, pins.release_version)
    require(
        release.metadata["mapping_hash"] == proof["mapping_hash"] == resolver.mapping_hash
        and release.effective == proof["effective_from"] <= day,
        "wrong mapping or release era",
    )
    return release, proof


def _cutoff(
    settings: AppSettings,
    day: str,
    resolver: SecurityIdentityResolver,
    frozen: Path | None,
) -> pd.DataFrame:
    if frozen is not None:
        return pd.read_parquet(frozen / TAIL)
    store = ParquetDataStore(settings.paths.parquet_store)
    frames = canonicalize_security_datasets(
        {
            name: store.read_dataset(get_dataset_spec(name), start_date=day, end_date=day)
            for name in ("daily", "adj_factor")
        },
        resolver,
    )
    return adj.source_rows(frames["daily"], frames["adj_factor"], [day])


def _project(
    release: adj.Release, days: list[str], frames: Frames, tail: pd.DataFrame, proof: Record
) -> pd.DataFrame:
    meta = release.metadata
    require(meta["through"] == days[-2] and meta["start"] <= days[0], "release coverage mismatch")
    parent = pd.read_parquet(
        release.folder / "parent.parquet", filters=[("trade_date", ">=", days[0])]
    ).sort_values(adj.KEYS, ignore_index=True)
    require(
        list(tail.columns) == list(parent.columns)
        and adj.session_hashes(tail) == proof["observed"]
        and adj.session_hashes(parent) == {d: meta["sessions"][d] for d in days[:-1]},
        "quote session mismatch",
    )
    whole = pd.concat([parent, tail], ignore_index=True)
    require(not whole.duplicated(adj.KEYS).any(), "duplicate release keys")
    raw = adj.source_rows(frames["daily"], frames["adj_factor"], days)
    selected = whole.ts_code.isin(raw.ts_code.unique())
    subset = whole.loc[selected, raw.columns].reset_index(drop=True)
    require(subset.equals(raw), "observation and release sources differ")
    # Validate the entire market before projecting any prediction keys. Never
    # choose a subset of the patch from label availability or performance.
    revised = adj.repaired_rows(whole, release.patch(), meta["through"])
    return revised.loc[selected, list(frames["adj_factor"].columns)].reset_index(drop=True)


def load_inputs(
    settings: AppSettings, config: Path, pins: LabelPins, frozen: Path | None
) -> FrozenInputs:
    """Caller holds the configured production snapshot lock through read-back."""
    day = pins.as_of
    require(
        re.fullmatch(r"[0-9]{8}", day) and re.fullmatch(r"[a-f0-9]{64}", pins.release_version),
        "invalid input identity",
    )
    digest = config_hash(config)
    if not digest:
        raise DataValidationError("missing historical label configuration")
    resolver = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
    release, proof = _release(settings, pins, digest, resolver)
    directory = settings.paths.reports / "performance_observation" / day
    require(
        directory.resolve() == settings.paths.reports.resolve() / "performance_observation" / day
        and file_sha256(directory / "manifest.json") == pins.observation_manifest_sha256,
        "observation pin mismatch",
    )
    reviews = recorded_reviews(settings, [directory], day)
    result = read_observation_artifact(directory, reviews=reviews)
    if result is None:
        raise DataValidationError("incomplete historical observation")
    observations, manifest = result
    generation = manifest.get("label_generation", {})
    require(
        manifest["schema_version"] == 2
        and manifest["observation_as_of"] == day
        and manifest["config_hash"] == digest
        and manifest["coverage"]["backlog_rows"] == 0
        and generation.get("adjustment_policy") == "quoted_reference_chain_v1"
        and generation["settings"] == settings.labels.model_dump(mode="json"),
        "incompatible cutoff, policy or config",
    )
    keys = observations.loc[observations.horizon.eq(HORIZON)].copy()
    require(
        not keys.empty
        and keys.signal_date.nunique() == 1
        and keys.exit_date.eq(day).all()
        and not keys.duplicated(["model_id", "ts_code"]).any()
        and keys.observation_id.is_unique,
        "expected one nonempty H60 cohort maturing at cutoff",
    )
    frames = {}
    for name, expected in manifest["source_file_hashes"].items():
        source = directory / "sources" / f"{name}.parquet"
        require(file_sha256(source) == expected, "frozen input changed")
        frames[name] = pd.read_parquet(source)
    signal = str(keys.signal_date.iloc[0])
    days = adj.calendar_days(frames["trade_cal"], settings.data.calendar_exchange, signal, day)
    require(
        len(days) == HORIZON + 2
        and days[0] == signal
        and days[-1] == day
        and keys.entry_date.eq(days[1]).all(),
        "incomplete maturity calendar",
    )
    for name, frame in frames.items():
        if name not in ("labels", "trade_cal"):
            require(set(frame.trade_date) <= set(days), f"{name} outside session set")
    tail = _cutoff(settings, day, resolver, frozen)
    factors = _project(release, days, frames, tail, proof)
    require(
        file_sha256(directory / "manifest.json") == pins.observation_manifest_sha256,
        "observation changed during capture",
    )
    return FrozenInputs(
        keys,
        frames,
        factors,
        tail,
        {
            "config_hash": digest,
            "mapping_hash": resolver.mapping_hash,
            "label_policy": generation,
            "observation_hash": manifest["observation_hash"],
            "sessions": days,
            "release_manifest_sha256": file_sha256(release.folder / "manifest.json"),
            "release_through": release.metadata["through"],
            "effective_from": release.effective,
            "cutoff_session_hash": proof["observed"][day],
        },
    )
