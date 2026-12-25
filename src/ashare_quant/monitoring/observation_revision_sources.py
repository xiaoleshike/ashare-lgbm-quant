"""Evidence for one newly mature observation cohort, after the daily loop has sealed."""

from __future__ import annotations

import re
from dataclasses import asdict
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.features import adjustments as adj
from ashare_quant.features.adjustment_release import _validate_patch
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring.historical_label_sources import LabelPins, Record
from ashare_quant.monitoring.performance.validation import (
    validate_observation_frame,
    validate_source_manifest,
)
from ashare_quant.monitoring.performance_observation.admission import recorded_reviews
from ashare_quant.monitoring.performance_observation.hashing import frame_hash
from ashare_quant.monitoring.performance_observation.schemas import SUPPORTED_HORIZONS
from ashare_quant.monitoring.performance_observation.storage import read_observation_artifact
from ashare_quant.monitoring.performance_observation.timing import TimingLedger
from ashare_quant.orchestration.publication import validate_production_publication
from ashare_quant.utils.manifest import config_hash

ZONE = ZoneInfo("Asia/Shanghai")
CONTRACT = "observation_label_revision_authorization_v1"


def require(ok: object, reason: str) -> None:
    if not ok:
        raise DataValidationError(f"OBSERVATION_LABEL_AUTHORIZATION: {reason}")


def local_time(value: str, day: str) -> datetime:
    moment = datetime.fromisoformat(value)
    require(moment.tzinfo is not None, "missing timezone")
    moment = moment.astimezone(ZONE)
    require(moment.strftime("%Y%m%d") == day, "outside maturity day")
    return moment


def _stage(record: Record, name: str) -> Record:
    selected = [s for s in record["stages"] if s["name"] == name]
    require(len(selected) == 1 and selected[0]["status"] == "success", f"unsealed {name}")
    return dict(selected[0])


def _receipt(
    cfg: AppSettings, pins: LabelPins, observation: Path, config: str
) -> tuple[Record, datetime, str]:
    root, runs = cfg.paths.reports, cfg.paths.runs
    day, run_id = pins.as_of, pins.run_id
    require(re.fullmatch("[A-Za-z0-9_-]+", run_id), "invalid production run")
    run_path = runs / day / run_id / "manifest.json"
    receipt = root / day / "closed_loop" / run_id / "manifest.json"
    for base, path in ((runs, run_path), (root, receipt), (root, observation)):
        require(path.resolve() == base.resolve() / path.relative_to(base), "redirected evidence")
    validate_production_publication(
        reports_root=root,
        runs_root=runs,
        as_of=day,
        expected_run_id=run_id,
        run_manifest_path=run_path,
    )
    require(
        file_sha256(receipt) == pins.receipt_sha256
        and file_sha256(observation) == pins.observation_manifest_sha256,
        "wrong parent pin",
    )
    run = adj.document(run_path)
    loop = adj.document(receipt)
    # Publication validation seals the hard reports. Also require successful,
    # matching observation and feature stages, not just a successful daily run.
    for name in ("features_build", "performance_observation"):
        source = _stage(run, name)["result"]
        sealed = _stage(loop, name)
        require(
            source["status"] == "success"
            and source["metrics"] == sealed["metrics"]
            and source["artifact_paths"] == sealed["artifact_paths"],
            f"inconsistent {name} receipts",
        )
    generated = local_time(adj.document(observation)["generated_at"], day)
    end = local_time(run["end_time"], day)
    require(
        generated.time() >= max(time(15), time.fromisoformat(cfg.production.market_data_ready_time))
        and generated <= local_time(loop["created_at"], day) <= end,
        "inconsistent observation chronology",
    )
    observation_stage = _stage(loop, "performance_observation")
    hashes = observation_stage["artifact_hashes"]
    require(
        len(hashes) == 1
        and observation_stage["artifact_paths"] == list(hashes)
        and Path(next(iter(hashes))).absolute() == observation.absolute()
        and next(iter(hashes.values())) == pins.observation_manifest_sha256,
        "observation not sealed by run",
    )
    feature = _stage(loop, "features_build")["metrics"]["artifact_manifest"]
    require(
        feature["config_hash"] == config
        and feature["requested_start_date"] == feature["requested_end_date"] == day,
        "not a single-day feature receipt",
    )
    proof = dict(feature["feature_adjustment"])
    require(
        proof.pop("digest") == adj.digest(proof)
        and "close_permit" not in proof
        and proof["start"] == proof["end"] == day
        and proof["version"] == pins.release_version,
        "invalid or emergency feature proof",
    )
    return proof, end, file_sha256(run_path)


def _cohort(
    cfg: AppSettings, pins: LabelPins, horizon: int, directory: Path, config: str
) -> tuple[Record, list[str]]:
    day = pins.as_of
    reviews = recorded_reviews(cfg, [directory], day)
    result = read_observation_artifact(directory, reviews=reviews)
    if result is None:
        raise DataValidationError("incomplete observation")
    frame, manifest = result
    validate_source_manifest(manifest, day)
    validate_observation_frame(frame, day)
    require(
        manifest["schema_version"] == 2
        and manifest["config_hash"] == config
        and manifest["coverage"]["backlog_rows"] == 0
        and "shadow_timing" in manifest
        and manifest["label_generation"].get("adjustment_policy") == "quoted_reference_chain_v1"
        and manifest["label_generation"]["settings"] == cfg.labels.model_dump(mode="json"),
        "incompatible observation or backlog",
    )
    timing = TimingLedger(cfg.paths.reports, cfg.paths.runs)
    timing.audit(frame, manifest)
    selected = frame.loc[frame.horizon.eq(horizon)]
    require(
        not selected.empty
        and selected.signal_date.nunique() == 1
        and selected.exit_date.eq(day).all()
        and len(timing.eligible(selected)) == len(selected)
        and not selected.qualification_only.any()
        and not selected.signal_date.isin(manifest.get("shadow_qualifications", {})).any(),
        "expected one ordinary on-time cohort maturing today",
    )
    signal = str(selected.signal_date.iloc[0])
    calendar = pd.read_parquet(directory / "sources/trade_cal.parquet")
    sessions = adj.calendar_days(
        calendar, cfg.data.calendar_exchange, str(frame.signal_date.min()), day
    )
    require(
        len(sessions) >= horizon + 2
        and sessions[-1] == day
        and sessions[-horizon - 2] == signal
        and selected.entry_date.eq(sessions[-horizon - 1]).all(),
        "cohort calendar mismatch",
    )
    return {
        "signal_date": signal,
        "entry_date": sessions[-horizon - 1],
        "horizon": horizon,
        "prediction_keys": len(selected),
        "securities": selected.ts_code.nunique(),
        "observation_hash": manifest["observation_hash"],
        "source_identity_hash": manifest["source_identity_hash"],
        "timing_hash": manifest["shadow_timing"]["timing_hash"],
        "cohort_hash": frame_hash(selected.sort_values("observation_id", ignore_index=True)),
        "label_policy": manifest["label_generation"],
    }, sessions


def _tail(cfg: AppSettings, resolver: SecurityIdentityResolver, dates: list[str]) -> pd.DataFrame:
    store = ParquetDataStore(cfg.paths.parquet_store)

    def read(name: str) -> pd.DataFrame:
        raw = store.read_dataset(get_dataset_spec(name), dates[0], dates[-1])
        return resolver.canonicalize_frame(raw, name)

    return adj.source_rows(read("daily"), read("adj_factor"), dates)


def _chain(
    cfg: AppSettings,
    pins: LabelPins,
    proof: Record,
    sessions: list[str],
    directory: Path,
    frozen: Path | None,
) -> tuple[Record, pd.DataFrame]:
    base = cfg.paths.processed_data
    folder = base / adj.ROOT / "versions" / pins.release_version
    require(folder.resolve() == base.resolve() / folder.relative_to(base), "redirected version")
    release = adj.load_version(folder, pins.release_version)
    resolver = SecurityIdentityResolver.from_path(cfg.security_identity.mapping_path)
    meta = release.metadata
    through = meta["through"]
    require(
        meta["mapping_hash"] == proof["mapping_hash"] == resolver.mapping_hash
        and release.effective == proof["effective_from"] <= pins.as_of
        and meta["start"] <= proof["history_start"] <= sessions[0] <= through < pins.as_of
        and through in sessions,
        "release, mapping or overlap mismatch",
    )
    # Never splice a subset of a security's patch, or infer the tail from just
    # the last observed quote. Require an unbroken overlap with the frozen calendar.
    dates = sessions[sessions.index(through) + 1 :]
    require(
        dates[0] == release.effective
        and sorted(proof["observed"]) == dates
        and sorted({through, *sessions[-2:]}) == proof["probed"],
        "incomplete tail or anchors",
    )
    parent = pd.read_parquet(folder / "parent.parquet").sort_values(adj.KEYS, ignore_index=True)
    hashes = adj.session_hashes(parent)
    require(
        hashes == meta["sessions"]
        and list(hashes) == adj.document(folder / "evidence.json")["sessions"]
        and min(hashes) == meta["start"]
        and max(hashes) == through
        and [d for d in hashes if d >= sessions[0]] == sessions[: -len(dates)],
        "release sessions differ",
    )
    candidate = adj.authenticated(folder / "candidate.json", meta["candidate"])
    patch = release.patch()
    _validate_patch(parent, patch, candidate)
    tail = (
        _tail(cfg, resolver, dates) if frozen is None else pd.read_parquet(frozen / "tail.parquet")
    )
    require(
        list(tail.columns) == list(parent.columns)
        and adj.session_hashes(tail) == proof["observed"]
        and adj.digest(
            {
                k: v
                for k, v in {**hashes, **proof["observed"]}.items()
                if k >= proof["history_start"]
            }
        )
        == proof["source_digest"],
        "tail or feature source differs",
    )
    whole = pd.concat([parent, tail], ignore_index=True)
    require(not whole.duplicated(adj.KEYS).any(), "duplicate chain keys")
    original = adj.source_rows(
        pd.read_parquet(directory / "sources/daily.parquet"),
        pd.read_parquet(directory / "sources/adj_factor.parquet"),
        sessions,
    )
    mask = whole.trade_date.isin(sessions) & whole.ts_code.isin(original.ts_code.unique())
    require(
        whole.loc[mask, original.columns].reset_index(drop=True).equals(original),
        "observation and release source differ",
    )
    revised = adj.repaired_rows(whole, patch, through)
    return {
        "release_manifest_sha256": file_sha256(folder / "manifest.json"),
        "mapping_hash": resolver.mapping_hash,
        "effective_from": release.effective,
        "through": through,
        "tail_sessions": proof["observed"],
        "feature_source": proof["source_digest"],
        "revised_sessions": adj.session_hashes(revised[revised.trade_date.isin(sessions)]),
    }, tail


def reconstruct(
    cfg: AppSettings,
    config: Path,
    pins: LabelPins,
    horizon: int,
    frozen: Path | None = None,
) -> tuple[Record, pd.DataFrame, datetime]:
    """Caller holds the production snapshot/writer lock. Never read an active pointer."""
    require(
        type(horizon) is int
        and horizon in SUPPORTED_HORIZONS
        and re.fullmatch("[0-9]{8}", pins.as_of)
        and re.fullmatch("[a-f0-9]{64}", pins.release_version),
        "invalid scope",
    )
    directory = cfg.paths.reports / "performance_observation" / pins.as_of
    digest = config_hash(config)
    if not digest:
        raise DataValidationError("missing label revision configuration")
    proof, end, run_hash = _receipt(cfg, pins, directory / "manifest.json", digest)
    cohort, sessions = _cohort(cfg, pins, horizon, directory, digest)
    chain, tail = _chain(cfg, pins, proof, sessions, directory, frozen)
    return (
        {
            "contract": CONTRACT,
            "purpose": "ISOLATED_OBSERVATION_LABEL_COMPARISON_ONLY",
            "pins": asdict(pins),
            "config_hash": digest,
            "run_manifest_sha256": run_hash,
            **cohort,
            **chain,
            "execution_authorized": False,
            "observation_replacement_authorized": False,
            "training_authorized": False,
            "promotion_authorized": False,
        },
        tail,
        end,
    )
