"""Immutable, retrospective-only comparison of frozen and revised H60 labels."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_quant.backtest.continuous_source import payload_hash, read_json
from ashare_quant.config.settings import AppSettings, LabelSettings
from ashare_quant.data.economic_event_sources import publish, validate_envelope
from ashare_quant.labels.builder import build_label_frame
from ashare_quant.labels.storage import LABEL_COLUMNS
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring.historical_label_sources import (
    HORIZON,
    TAIL,
    Frames,
    FrozenInputs,
    LabelPins,
    Record,
    load_inputs,
    require,
)
from ashare_quant.monitoring.performance_observation.adjustment import (
    ADJUSTMENT_CONFLICT,
    quarantine_adjustments,
)
from ashare_quant.monitoring.performance_observation.hashing import frame_hash
from ashare_quant.orchestration.lock import production_snapshot
from ashare_quant.utils.manifest import current_git_info

KIND = "historical_label_comparison"
SCOPE = {
    "scope": "RETROSPECTIVE_ONLY",
    "training_authorized": False,
    "observation_replacement_authorized": False,
    "execution_authorized": False,
}


def _producer() -> str:
    root = Path(__file__).parent.parent
    paths = (
        "monitoring/historical_labels.py",
        "monitoring/historical_label_sources.py",
        "monitoring/performance_observation/adjustment.py",
        "monitoring/performance_observation/label_inputs.py",
        "monitoring/performance_observation/storage.py",
        "monitoring/performance_observation/hashing.py",
        "features/adjustments.py",
        "labels/builder.py",
        "data/security_identity.py",
    )
    return payload_hash({name: file_sha256(root / name) for name in paths})


def _section(frames: Frames, policy: LabelSettings, signal: str) -> pd.DataFrame:
    built = build_label_frame(frames, policy, signal, signal, (HORIZON,))
    labels = quarantine_adjustments(
        built, frames["daily"], frames["adj_factor"], quantile_buckets=policy.quantile_buckets
    )
    universe = frames["universe"]
    eligible = universe.loc[
        universe.trade_date.eq(signal) & universe.in_base_universe.eq(True), "ts_code"
    ]
    require(
        not labels.empty
        and labels.ts_code.is_unique
        and sorted(labels.ts_code) == sorted(eligible),
        "incomplete signal population",
    )
    return labels.loc[:, list(LABEL_COLUMNS)].set_index("ts_code").sort_index()


def _status(labels: pd.DataFrame) -> pd.Series:
    return labels.label_unavailable_reason.where(~labels.is_label_available, "available")


def _compare(data: FrozenInputs, policy: LabelSettings) -> tuple[Frames, Record]:
    signal = str(data.keys.signal_date.iloc[0])
    frames = {k: v for k, v in data.frames.items() if k != "labels"}
    original = _section(frames, policy, signal)
    candidate = _section({**frames, "adj_factor": data.revised_factors}, policy, signal)
    old = data.frames["labels"]
    old = old.loc[old.horizon.eq(HORIZON), list(LABEL_COLUMNS)].set_index("ts_code").sort_index()
    require(
        set(old.index) == set(data.keys.ts_code) and set(old.index) <= set(original.index),
        "prediction population changed",
    )
    require(
        frame_hash(original.loc[old.index].reset_index(), integral=True)
        == frame_hash(old.reset_index(), integral=True),
        "historical labels differ from full original reconstruction",
    )
    before = _status(original)
    after = _status(candidate)
    recovered = before.eq(ADJUSTMENT_CONFLICT) & after.eq("available")
    require(
        original.index.equals(candidate.index)
        and (before.eq(after) | recovered).all()
        and not after.eq(ADJUSTMENT_CONFLICT).any()
        and all(
            original[k].equals(candidate[k])
            for k in ("entry_date", "exit_date", "trade_date", "horizon")
        ),
        "unresolved chain or changed dates/exclusions",
    )
    values = pd.to_numeric(candidate.future_excess_ret, errors="raise").astype(float)
    require(
        np.isfinite(values[candidate.is_label_available]).all()
        and values[~candidate.is_label_available].isna().all(),
        "invalid candidate availability",
    )
    # Keep the signal population distinct from the many-to-one model projection.
    links = data.keys[
        [
            "observation_id",
            "model_id",
            "signal_date",
            "horizon",
            "ts_code",
            "prediction_hash",
            "universe_hash",
            "label_status",
        ]
    ].copy()
    links["candidate_status"] = links.ts_code.map(after)
    require(links.label_status.eq(links.ts_code.map(before)).all(), "observation status differs")
    section = original[["trade_date", "horizon", "entry_date", "exit_date"]].copy()
    section["prediction_key_count"] = links.ts_code.value_counts().reindex(
        section.index, fill_value=0
    )
    section["original_status"] = before
    section["candidate_status"] = after
    changed = {}
    for field in (
        "entry_price",
        "exit_price",
        "stock_forward_ret",
        "benchmark_forward_ret",
        "future_excess_ret",
        "future_rank_pct",
        "future_quantile",
    ):
        left = pd.to_numeric(original[field], errors="raise").astype(float)
        right = pd.to_numeric(candidate[field], errors="raise").astype(float)
        section["original_" + field] = left
        section["candidate_" + field] = right
        changed[field] = int((original.is_label_available & left.ne(right)).loc[old.index].sum())
    summary = {
        **SCOPE,
        "signal_date": signal,
        "horizon": HORIZON,
        "cross_section_rows": len(section),
        "rank_population_original": int(original.is_label_available.sum()),
        "rank_population_candidate": int(candidate.is_label_available.sum()),
        "prediction_securities": len(old),
        "prediction_keys": len(links),
        "original_counts": before.loc[old.index].value_counts().to_dict(),
        "candidate_counts": after.loc[old.index].value_counts().to_dict(),
        "recovered_securities": int(recovered.loc[old.index].sum()),
        "recovered_keys": int(links.label_status.eq(ADJUSTMENT_CONFLICT).sum()),
        "changed_previously_available": changed,
        "models": {
            model: {
                "keys": len(g),
                "original": g.label_status.value_counts().to_dict(),
                "candidate": g.candidate_status.value_counts().to_dict(),
            }
            for model, g in links.groupby("model_id")
        },
    }
    return {
        TAIL: data.tail,
        "cross_section.parquet": section.reset_index(),
        "prediction_links.parquet": links.sort_values("observation_id", ignore_index=True),
    }, summary


@dataclass(frozen=True)
class _Comparison:
    identity: Record
    frames: Frames
    summary: Record

    def check(self, path: Path) -> None:
        require(
            not path.is_symlink() and not (path / "manifest.json").is_symlink(),
            "redirected comparison",
        )
        manifest = validate_envelope(path, KIND)
        require(
            payload_hash(manifest["logical_identity"]) == payload_hash(self.identity)
            and set(manifest["artifact_hashes"]) == {*self.frames, "summary.json"}
            and payload_hash(read_json(path / "summary.json")) == payload_hash(self.summary),
            "historical comparison reconstruction mismatch",
        )
        for name, expected in self.frames.items():
            actual = pd.read_parquet(path / name)
            require(actual.equals(expected), f"historical table differs: {name}")


def _build(
    settings: AppSettings, config: Path, pins: LabelPins, frozen: Path | None = None
) -> _Comparison:
    data = load_inputs(settings, config, pins, frozen)
    frames, summary = _compare(data, settings.labels)
    identity = {
        "contract": KIND + "_v1",
        **SCOPE,
        "pins": asdict(pins),
        "sources": data.provenance,
        "producer_sha256": _producer(),
        "summary_hash": payload_hash(summary),
        "tables": {name: frame_hash(frame) for name, frame in frames.items()},
    }
    return _Comparison(identity, frames, summary)


def _root(settings: AppSettings) -> Path:
    root = settings.paths.reports / "research_historical_labels"
    require(not root.is_symlink(), "redirected research root")
    return root


def publish_comparison(settings: AppSettings, config: Path, pins: LabelPins) -> Path:
    """Only publish into the isolated research root, under the production snapshot lock."""
    with production_snapshot(settings.paths.runs):
        root = _root(settings)
        built = _build(settings, config, pins)
        return publish(
            root,
            KIND,
            built.identity,
            {"producer_git": current_git_info()},
            {},
            {"summary.json": built.summary},
            built.check,
            documents={k: v.to_parquet(index=False) for k, v in built.frames.items()},
        )


def validate_comparison(settings: AppSettings, config: Path, artifact: Path, digest: str) -> None:
    """Replay the sealed parent and both cross-sections without reading mutable raw data."""
    with production_snapshot(settings.paths.runs):
        manifest = artifact / "manifest.json"
        require(
            artifact.parent.absolute() == _root(settings).absolute()
            and not artifact.is_symlink()
            and not manifest.is_symlink()
            and file_sha256(manifest) == digest,
            "wrong location or comparison pin",
        )
        envelope = validate_envelope(artifact, KIND)
        identity = envelope["logical_identity"]
        require(identity["producer_sha256"] == _producer(), "unsupported comparison producer")
        pins = LabelPins(**identity["pins"])
        _build(settings, config, pins, artifact).check(artifact)
        require(file_sha256(manifest) == digest, "comparison changed during validation")
