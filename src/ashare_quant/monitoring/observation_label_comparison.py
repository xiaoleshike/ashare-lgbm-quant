"""Manual two-track comparison of a sealed, newly mature observation cohort."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_quant.backtest.continuous_source import payload_hash
from ashare_quant.config.settings import AppSettings, LabelSettings
from ashare_quant.data.economic_event_sources import publish, validate_envelope
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features import adjustments as adj
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring import observation_label_authorization as auth
from ashare_quant.monitoring.historical_label_sources import Frames, LabelPins, Record
from ashare_quant.monitoring.observation_revision_sources import local_time
from ashare_quant.monitoring.performance_observation.adjustment import ADJUSTMENT_CONFLICT
from ashare_quant.monitoring.performance_observation.hashing import frame_hash
from ashare_quant.monitoring.performance_observation.label_inputs import labels_from_inputs
from ashare_quant.monitoring.performance_observation.schemas import SUPPORTED_HORIZONS
from ashare_quant.monitoring.performance_observation.storage import normalize_observation_lineage
from ashare_quant.orchestration.lock import production_snapshot
from ashare_quant.orchestration.shadow_qualification import read_qualification_object as read

KIND = "observation_label_comparison"
ROOT = "research_observation_label_comparisons"
VALUES = (
    "entry_price",
    "exit_price",
    "stock_forward_ret",
    "benchmark_forward_ret",
    "future_excess_ret",
    "future_rank_pct",
    "future_quantile",
)


def _require(ok: object, reason: str) -> None:
    if not ok:
        raise DataValidationError(f"OBSERVATION_LABEL_COMPARISON: {reason}")


def _producer() -> str:
    return payload_hash(
        {"authorization": auth._producer(), "comparison": file_sha256(Path(__file__))}
    )


def _factors(cfg: AppSettings, scope: Record, grant: Path, inputs: Frames) -> pd.DataFrame:
    """Project the authorized whole-market chain, never the active or live raw series."""
    version = scope["pins"]["release_version"]
    folder = cfg.paths.processed_data / adj.ROOT / "versions" / version
    release = adj.load_version(folder, version)
    days = sorted(scope["revised_sessions"])
    parent = pd.read_parquet(folder / "parent.parquet", filters=[("trade_date", ">=", days[0])])
    tail = pd.read_parquet(grant / "tail.parquet")
    chain = pd.concat([parent, tail], ignore_index=True).sort_values(adj.KEYS, ignore_index=True)
    raw = adj.source_rows(inputs["daily"], inputs["adj_factor"], days)
    mask = chain.ts_code.isin(raw.ts_code.unique())
    _require(
        chain.loc[mask, raw.columns].reset_index(drop=True).equals(raw),
        "original factor projection differs",
    )
    revised = adj.repaired_rows(chain, release.patch(), scope["through"])
    _require(adj.session_hashes(revised) == scope["revised_sessions"], "revised session mismatch")
    return revised.loc[mask, list(inputs["adj_factor"].columns)].reset_index(drop=True)


def _tracks(
    policy: LabelSettings, keys: pd.DataFrame, inputs: Frames, revised: pd.DataFrame
) -> tuple[Frames, Record]:
    """Rank the entire frozen signal section first, then link each model's prediction."""
    _require(
        not keys.empty
        and keys.signal_date.nunique() == keys.horizon.nunique() == 1
        and keys.observation_id.is_unique
        and not keys.duplicated(["model_id", "ts_code"]).any(),
        "invalid keys",
    )
    signal = str(keys.signal_date.iloc[0])
    horizon = int(keys.horizon.iloc[0])
    universe = inputs["universe"]
    eligible = universe.loc[
        universe.trade_date.eq(signal) & universe.in_base_universe.eq(True), ["ts_code"]
    ].assign(signal_date=signal, horizon=horizon)
    _require(
        eligible.ts_code.is_unique and keys.ts_code.isin(eligible.ts_code).all(),
        "incomplete signal population",
    )
    frozen = inputs["labels"]
    old = frozen.loc[frozen.horizon.eq(horizon)].set_index("ts_code").sort_index()
    frames = {k: v for k, v in inputs.items() if k != "labels"}
    section = pd.DataFrame(index=pd.Index(eligible.ts_code).sort_values())
    section["prediction_key_count"] = keys.ts_code.value_counts().reindex(
        section.index, fill_value=0
    )
    dates = ["trade_date", "horizon", "entry_date", "exit_date"]
    for track, factors in (("original", frames["adj_factor"]), ("candidate", revised)):
        labels = labels_from_inputs(eligible, {**frames, "adj_factor": factors}, policy)
        rows = labels.set_index("ts_code").sort_index()
        _require(rows.index.equals(section.index), "changed rank population keys")
        if track == "original":
            _require(
                sorted(keys.ts_code.unique()) == list(old.index)
                and frame_hash(rows.loc[old.index].reset_index(), integral=True)
                == frame_hash(old.reset_index(), integral=True),
                "original label reconstruction differs",
            )
            section[dates] = rows[dates]
        else:
            _require(rows[dates].equals(section[dates]), "changed label dates")
        valid = rows.is_label_available
        section[track + "_status"] = rows.label_unavailable_reason.where(~valid, "available")
        values = rows[list(VALUES)].apply(pd.to_numeric, errors="raise").astype(float)
        _require(
            np.isfinite(values.loc[valid]).all().all() and values.loc[~valid].isna().all().all(),
            "invalid target availability",
        )
        section = section.join(values.add_prefix(track + "_"), validate="1:1")

    before, after = section.original_status, section.candidate_status
    recovered = before.eq(ADJUSTMENT_CONFLICT) & after.eq("available")
    _require(
        (before.eq(after) | recovered).all() and not after.eq(ADJUSTMENT_CONFLICT).any(),
        "changed exclusion or unresolved adjustment",
    )
    available = before.eq("available")
    _require(
        section.loc[available, "original_benchmark_forward_ret"].equals(
            section.loc[available, "candidate_benchmark_forward_ret"]
        ),
        "benchmark changed",
    )
    links = keys[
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
    _require(links.label_status.eq(links.ts_code.map(before)).all(), "original status mismatch")
    links["candidate_status"] = links.ts_code.map(after)
    previously_available = old.index[old.is_label_available]
    changed = pd.DataFrame(
        {
            k: section.loc[available, "original_" + k].ne(section.loc[available, "candidate_" + k])
            for k in VALUES
        }
    )
    summary = {
        "signal_date": signal,
        "horizon": horizon,
        "cross_section_rows": len(section),
        "rank_population_original": int(before.eq("available").sum()),
        "rank_population_candidate": int(after.eq("available").sum()),
        "prediction_securities": len(old),
        "prediction_keys": len(links),
        "original_counts": before.loc[old.index].value_counts().to_dict(),
        "candidate_counts": after.loc[old.index].value_counts().to_dict(),
        "recovered_securities": int(recovered.loc[old.index].sum()),
        "recovered_keys": int(links.ts_code.map(recovered).sum()),
        "changed_previously_available": changed.loc[previously_available].sum().to_dict(),
        "changed_full_section_previously_available": changed.sum().to_dict(),
        "models": {
            name: {
                "keys": len(group),
                "original": group.label_status.value_counts().to_dict(),
                "candidate": group.candidate_status.value_counts().to_dict(),
            }
            for name, group in links.groupby("model_id")
        },
    }
    return {
        "cross_section.parquet": section.reset_index(),
        "prediction_links.parquet": links.sort_values("observation_id", ignore_index=True),
    }, summary


@dataclass(frozen=True)
class _Comparison:
    identity: Record
    tables: Frames
    summary: Record

    def check(self, path: Path) -> None:
        _require(not path.is_symlink() and not (path / "manifest.json").is_symlink(), "redirect")
        manifest = validate_envelope(path, KIND)
        _require(
            payload_hash(manifest["logical_identity"]) == payload_hash(self.identity)
            and set(manifest["artifact_hashes"]) == {*self.tables, "summary.json"}
            and payload_hash(read(path / "summary.json")) == payload_hash(self.summary),
            "comparison reconstruction differs",
        )
        for name, frame in self.tables.items():
            _require(pd.read_parquet(path / name).equals(frame), f"changed table: {name}")


def _build(cfg: AppSettings, scope: Record, grant: Path, digest: str) -> _Comparison:
    pins = LabelPins(**scope["pins"])
    obs = cfg.paths.reports / "performance_observation" / pins.as_of
    _require(
        file_sha256(obs / "manifest.json") == pins.observation_manifest_sha256,
        "changed observation",
    )
    manifest = read(obs / "manifest.json")
    frame = normalize_observation_lineage(pd.read_parquet(obs / "observation.parquet"))
    keys = frame.loc[frame.horizon.eq(scope["horizon"])].sort_values(
        "observation_id", ignore_index=True
    )
    _require(frame_hash(keys) == scope["cohort_hash"], "changed cohort")
    inputs = {}
    for name, expected in manifest["source_file_hashes"].items():
        source = obs / "sources" / f"{name}.parquet"
        _require(file_sha256(source) == expected, "changed frozen source")
        inputs[name] = pd.read_parquet(source)
    tables, counts = _tracks(cfg.labels, keys, inputs, _factors(cfg, scope, grant, inputs))
    summary = {
        **counts,
        "as_of": pins.as_of,
        "entry_date": scope["entry_date"],
        "scope": scope["purpose"],
        "observation_replacement_authorized": False,
        "execution_authorized": False,
        "training_authorized": False,
        "promotion_authorized": False,
    }
    _require(file_sha256(grant / "manifest.json") == digest, "changed authorization")
    identity = {
        "contract": KIND + "_v1",
        "producer_sha256": _producer(),
        "authorization_id": grant.name,
        "authorization_manifest_sha256": digest,
        "preview_sha256": payload_hash(scope),
        "decision_sha256": read(grant / "manifest.json")["logical_identity"]["decision_sha256"],
        "pins": scope["pins"],
        "horizon": scope["horizon"],
        "cohort_hash": scope["cohort_hash"],
        "summary_hash": payload_hash(summary),
        "tables": {k: frame_hash(v) for k, v in tables.items()},
    }
    return _Comparison(identity, tables, summary)


def _root(cfg: AppSettings) -> Path:
    path = cfg.paths.reports / ROOT
    _require(not path.is_symlink(), "redirected research root")
    return path


def publish_comparison(
    cfg: AppSettings, config: Path, pins: LabelPins, horizon: int, grant: Path, digest: str
) -> Path:
    """Require live permission even for an idempotent retry. No preview or raw-data fallback."""
    with production_snapshot(cfg.paths.runs):
        scope = auth.require_authorization(cfg, config, pins, horizon, grant, digest)
        built = _build(cfg, scope, grant, digest)
        now = local_time(auth._now().isoformat(), pins.as_of)
        issued = local_time(read(grant / "manifest.json")["locators"]["issued_at"], pins.as_of)

        def check(path: Path) -> None:
            built.check(path)
            compared = local_time(
                read(path / "manifest.json")["locators"]["compared_at"], pins.as_of
            )
            _require(
                issued <= compared <= local_time(auth._now().isoformat(), pins.as_of),
                "invalid comparison time",
            )

        return publish(
            _root(cfg),
            KIND,
            built.identity,
            {"compared_at": now.isoformat()},
            {},
            {"summary.json": built.summary},
            check,
            documents={k: v.to_parquet(index=False) for k, v in built.tables.items()},
        )


def validate_comparison(cfg: AppSettings, config: Path, artifact: Path, digest: str) -> None:
    """Archive replay checks the original grant and dates but cannot create a comparison."""
    with production_snapshot(cfg.paths.runs):
        path = artifact / "manifest.json"
        _require(
            artifact.parent.absolute() == _root(cfg).absolute()
            and not artifact.is_symlink()
            and not path.is_symlink()
            and file_sha256(path) == digest,
            "wrong comparison path or digest",
        )
        manifest = validate_envelope(artifact, KIND)
        identity = manifest["logical_identity"]
        day = identity["pins"]["as_of"]
        horizon = identity["horizon"]
        name = identity["authorization_id"]
        _require(
            identity["producer_sha256"] == _producer()
            and re.fullmatch("[0-9]{8}", day)
            and type(horizon) is int
            and horizon in SUPPORTED_HORIZONS
            and re.fullmatch(auth.KIND + "_[0-9a-f]{24}", name),
            "invalid comparison producer or scope",
        )
        grant = auth._slot(cfg, day, horizon) / name
        pin = identity["authorization_manifest_sha256"]
        scope, issued = auth._replay(cfg, config, grant, pin)
        compared = local_time(manifest["locators"]["compared_at"], day)
        _require(issued <= compared <= auth._now(), "invalid comparison time")
        _build(cfg, scope, grant, pin).check(artifact)
        _require(file_sha256(path) == digest, "comparison changed during validation")
