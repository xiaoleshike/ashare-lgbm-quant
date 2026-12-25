"""Retrospective diagnostics for a sealed production day with missing monitoring."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.backtest.continuous_source import payload_hash, read_json
from ashare_quant.config.settings import AppSettings
from ashare_quant.data.economic_event_sources import (
    content_hash,
    publish,
    records,
    validate_envelope,
)
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features.adjustments import verify_feature_release
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.monitoring.alerts.evaluator import evaluate_alerts
from ashare_quant.monitoring.alerts.rules import configured_rules
from ashare_quant.monitoring.alerts.storage import metric_source_hashes
from ashare_quant.monitoring.current_drift import _read_sample, compare_samples, load_current_sample
from ashare_quant.monitoring.health import build_health_metrics
from ashare_quant.monitoring.performance.service import PerformanceMonitoringService
from ashare_quant.monitoring.portfolio import build_portfolio_metrics
from ashare_quant.monitoring.schemas import MonitoringSources
from ashare_quant.monitoring.validation import validate_monitoring_sources
from ashare_quant.orchestration.lock import production_runs_root, production_snapshot
from ashare_quant.orchestration.publication_access import report_settings
from ashare_quant.paper_trading.storage import read_ledger
from ashare_quant.utils.manifest import config_hash, current_git_info

KIND = "historical_monitor_supplement"
SAMPLE = "prediction_feature_sample.parquet"
type Record = dict[str, Any]


def _producer() -> Record:
    # Record the writer, not a whitelist for downstream use. The externally pinned
    # manifest authenticates this metadata; readers must still reproduce every result.
    here = Path(__file__).parent
    modules = (
        "historical_supplement",
        "current_drift",
        "health",
        "portfolio",
        "validation",
        "performance/service",
        "performance/aggregation",
        "performance/loader",
        "alerts/evaluator",
        "alerts/rules",
        "../models/drift_metrics",
    )
    return {
        "producer_git": current_git_info(),
        "producer_sha256": payload_hash({m: file_sha256(here / (m + ".py")) for m in modules}),
    }


@dataclass(frozen=True)
class RecoveryInputs:
    as_of: str
    run_id: str
    receipt_sha256: str
    observation_manifest_sha256: str


def _pinned(path: Path, digest: str) -> Record:
    if path.is_symlink() or file_sha256(path) != digest:
        raise DataValidationError(f"historical monitor pin mismatch: {path}")
    return read_json(path)


def _parents(
    root: Path, request: RecoveryInputs, sources: MonitoringSources, config_digest: str
) -> tuple[Record, Record]:
    # validate_monitoring_sources has already checked the successful run, seal,
    # projection and report hashes. Never use a caller-supplied path to locate a run.
    day = request.as_of
    if sources.production_summary["run_id"] != request.run_id:
        raise DataValidationError("historical monitor production run mismatch")
    receipt = _pinned(
        root / day / "closed_loop" / request.run_id / "manifest.json", request.receipt_sha256
    )
    stages = {s["name"]: s for s in receipt["stages"]}
    live = root / "model_monitor" / day
    if (
        live.exists()
        or live.is_symlink()
        or receipt.get("monitor_run_id") is not None
        or any(
            stages.get(name, {}).get("status") != "warning"
            or stages[name]["metrics"].get("component_status") != "failed"
            or stages[name]["artifact_paths"]
            or stages[name]["artifact_hashes"]
            for name in ("performance_observation", "monitoring")
        )
        or any(
            stages.get(name, {}).get("status") != "success"
            for name in ("features_build", "paper_trading_daily", "shadow_prediction")
        )
    ):
        raise DataValidationError("not a sealed failed observation and monitor pair")
    features = stages["features_build"]["metrics"]["artifact_manifest"]
    observation = _pinned(
        root / "performance_observation" / day / "manifest.json",
        request.observation_manifest_sha256,
    )
    if (
        observation.get("schema_version") != 2
        or observation.get("observation_as_of") != day
        or observation.get("maturity_through") != day
        or observation.get("coverage", {}).get("backlog_rows") != 0
        or features.get("requested_end_date") != day
        or not (
            features.get("config_hash")
            == sources.prediction_manifest["config_hash"]
            == observation.get("config_hash")
            == config_digest
        )
    ):
        raise DataValidationError("incomplete observation cutoff or configuration mismatch")
    return features, observation


def _drift(
    settings: AppSettings,
    sources: MonitoringSources,
    predictions: pd.DataFrame,
    features_manifest: Record,
    frozen: Path | None,
) -> tuple[pd.DataFrame, Record]:
    day = sources.as_of
    if frozen is None:
        processed = settings.paths.processed_data
        path = processed / "features_daily" / "_manifest.json"
        if read_json(path) != features_manifest:
            raise DataValidationError("sealed feature generation no longer current")
        verify_feature_release(processed, day, features_manifest)
        sample, features = load_current_sample(settings, sources, predictions)
        if read_json(path) != features_manifest:
            raise DataValidationError("feature generation changed during capture")
    else:
        # After the next feature build only the pinned projection represents this capture.
        sample = pd.read_parquet(frozen / SAMPLE)
        features = tuple(sample.columns[2:])
    keys = ["trade_date", "ts_code"]
    expected = predictions[keys].sort_values(keys).reset_index(drop=True)
    if not features or list(sample.columns[:2]) != keys or not sample[keys].equals(expected):
        raise DataValidationError("historical drift prediction keys differ")
    identity = dict(
        model_id=sources.model_id, feature_hash=sources.feature_hash, features=list(features)
    )
    directory = (
        settings.paths.reports / "current_drift" / "references" / canonical_payload_hash(identity)
    )
    reference, manifest = _read_sample(directory)
    if (
        any(manifest.get(k) != v for k, v in identity.items())
        or manifest["as_of"] >= day
        or set(reference.trade_date.astype(str)) != {manifest["as_of"]}
        or reference.duplicated(keys).any()
    ):
        raise DataValidationError("invalid historical drift reference")
    return sample, {
        **compare_samples(reference, sample, features),
        "status": "RETROSPECTIVE_ONLY",
        "reference_kind": "deployment_monitoring_reference",
        "reference_date": manifest["as_of"],
        "reference_manifest_sha256": file_sha256(directory / "manifest.json"),
        "measurement_date": day,
        "feature_hash": sources.feature_hash,
        "sample_hash": content_hash(sample),
    }


@dataclass(frozen=True)
class _Build:
    identity: Record
    objects: Record
    sample: pd.DataFrame

    def check(self, folder: Path) -> None:
        if folder.is_symlink() or (folder / "manifest.json").is_symlink():
            raise DataValidationError("redirected historical monitor supplement")
        manifest = validate_envelope(folder, KIND)
        provenance = manifest["locators"]
        if (
            payload_hash(manifest["logical_identity"]) != payload_hash(self.identity)
            or set(provenance) != {"producer_git", "producer_sha256"}
            or not re.fullmatch("[0-9a-f]{64}", provenance["producer_sha256"])
            or set(manifest["artifact_hashes"]) != {*self.objects, SAMPLE}
            or content_hash(pd.read_parquet(folder / SAMPLE)) != content_hash(self.sample)
            or any(
                payload_hash(read_json(folder / name)) != payload_hash(value)
                for name, value in self.objects.items()
            )
        ):
            raise DataValidationError("historical monitor reconstruction mismatch")


def _build(
    settings: AppSettings, config: Path, request: RecoveryInputs, frozen: Path | None = None
) -> _Build:
    paths = settings.paths
    day = request.as_of
    sources, predictions, _ = validate_monitoring_sources(
        as_of=day, reports_root=paths.reports, config_path=config, include_historical_drift=False
    )
    digest = config_hash(config)
    if digest is None:
        raise DataValidationError("historical monitor requires a pinned configuration")
    features, observation = _parents(paths.reports, request, sources, digest)
    sample, drift = _drift(settings, sources, predictions, features, frozen)
    health = build_health_metrics(replace(sources, drift_reference=drift), predictions).to_dict()
    ids = tuple(p.portfolio_id for p in settings.paper_trading.portfolios)
    for portfolio in ids:
        curve = read_ledger(paths.paper_trading / portfolio / "equity_curve.parquet")
        if curve.empty or curve.as_of.astype(str).eq(day).sum() != 1:
            raise DataValidationError(f"missing or duplicate historical NAV: {portfolio}")
    portfolios, paper_hashes = build_portfolio_metrics(
        as_of=day, paper_root=paths.paper_trading, portfolio_ids=ids
    )
    performance = PerformanceMonitoringService(
        settings=settings,
        reports_root=paths.reports,
        config_path=config,
        runs_root=production_runs_root(paths.paper_trading),
    ).build(day)
    history = performance.manifest["source_observation_hashes"]
    expected = canonical_payload_hash(
        {"manifest": observation, "manifest_file_sha256": request.observation_manifest_sha256}
    )
    counts = performance.manifest["row_counts"]
    if (
        history.get(day) != expected
        or counts["observations"] != observation["coverage"]["total_mature_rows"]
    ):
        raise DataValidationError("performance did not consume exact recovered cutoff")

    # Evaluate thresholds only: no historical alert lifecycle, dispatch or governance writes.
    evaluation = evaluate_alerts(
        health=health,
        performance=performance.metrics,
        portfolios=portfolios,
        rules=configured_rules(settings.monitoring.alerts),
        source_artifact_hash=canonical_payload_hash(
            metric_source_hashes(health, performance.metrics, portfolios)
        ),
    )
    objects = {
        "health.json": health,
        "performance.json": performance.summary,
        "portfolios.json": {"portfolios": records(portfolios)},
        "thresholds.json": {
            "candidates": [asdict(c) for c in evaluation.candidates],
            "warnings": list(evaluation.warnings),
            "evaluated_alert_ids": sorted(evaluation.evaluated_alert_ids),
        },
        "summary.json": {
            "as_of": day,
            "scope": "RETROSPECTIVE_ONLY",
            "original_monitor_status": "failed",
            "alert_lifecycle_updated": False,
            "execution_authorized": False,
            "row_counts": counts,
            "shadow_timing": performance.manifest["shadow_timing"],
            "threshold_hits": len(evaluation.candidates),
            "portfolios": len(portfolios),
            "prediction_count": len(predictions),
            "candidate_count": health["candidate_count"],
        },
    }
    identity = {
        "contract": KIND + "_v1",
        "inputs": asdict(request),
        "config_hash": digest,
        "production": sources.source_hashes,
        "paper": paper_hashes,
        "observations": history,
        "feature_manifest_hash": payload_hash(features),
        "sample_hash": drift["sample_hash"],
        "report_hash": payload_hash(objects),
    }
    return _Build(identity, objects, sample)


def _root(settings: AppSettings) -> Path:
    root = settings.paths.reports / "historical_monitor_supplements"
    if root.is_symlink():
        raise DataValidationError("redirected historical monitor root")
    return root


def publish_supplement(settings: AppSettings, config: Path, request: RecoveryInputs) -> Path:
    """Append an isolated diagnostic. Never invoke the live monitor or its producers."""
    with production_snapshot(settings.paths.runs), report_settings(settings):
        root = _root(settings)
        built = _build(settings, config, request)
        return publish(
            root,
            KIND,
            built.identity,
            _producer(),
            {},
            built.objects,
            built.check,
            documents={SAMPLE: built.sample.to_parquet(index=False)},
        )


def validate_supplement(settings: AppSettings, config: Path, artifact: Path, digest: str) -> None:
    """Rebuild from sealed reports, the pinned feature sample and observation history."""
    with production_snapshot(settings.paths.runs), report_settings(settings):
        if artifact.parent.absolute() != _root(settings).absolute() or artifact.is_symlink():
            raise DataValidationError("unexpected historical supplement location")
        _pinned(artifact / "manifest.json", digest)
        manifest = validate_envelope(artifact, KIND)
        request = RecoveryInputs(**manifest["logical_identity"]["inputs"])
        _build(settings, config, request, artifact).check(artifact)
        _pinned(artifact / "manifest.json", digest)
