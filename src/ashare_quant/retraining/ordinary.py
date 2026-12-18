"""Read-only trigger diagnostics from the ordinary subset of verified observations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.drift_metrics import (
    fit_psi_edges,
    ks_statistic,
    population_stability_index,
)
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.monitoring.alerts.evaluator import evaluate_alerts
from ashare_quant.monitoring.alerts.rules import configured_rules
from ashare_quant.monitoring.alerts.storage import load_monitor_metrics, read_alert_output
from ashare_quant.monitoring.current_drift import _read_sample
from ashare_quant.monitoring.performance.aggregation import aggregate_performance
from ashare_quant.monitoring.performance.loader import load_observation_sources
from ashare_quant.orchestration.lock import production_runs_root
from ashare_quant.retraining.configuration import RetrainingPolicy
from ashare_quant.retraining.evaluator import evaluate_sources
from ashare_quant.retraining.rules import _finite
from ashare_quant.retraining.schemas import RetrainingEvidence, RetrainingSources
from ashare_quant.retraining.validators import (
    _load_json,
    _reference,
    _validate_drift_reference,
    evidence_hash,
    validate_as_of,
)

type Record = dict[str, Any]


def evaluate_ordinary(
    *,
    settings: AppSettings,
    as_of: str,
    policy: RetrainingPolicy,
    include_supplement: bool = False,
) -> Record:
    """Evaluate under the caller's production snapshot without issuing any request.

    The published monitor still describes its original population. Only its health
    signals are carried over. Recompute performance after validating the complete
    observation chain, then discard the in-memory trigger inputs.
    """
    validate_as_of(as_of)
    history = load_observation_sources(
        settings.paths.reports,
        as_of,
        runs_root=production_runs_root(settings.paths.paper_trading),
        settings=settings,
        include_supplement=include_supplement,
    )
    hashes = history.source_hashes
    supplement = f"{as_of}+supplement"
    if as_of not in hashes or (supplement in hashes) != include_supplement:
        raise DataValidationError("ordinary evaluation requires matching same-day observations")
    if type(history.backlog_rows) is not int or history.backlog_rows != 0:
        raise DataValidationError("ordinary evaluation requires a verified zero backlog")
    # The loader has already replayed each publication receipt against the entry deadline.
    timely = history.prospective
    restricted = timely.signal_date.isin(history.restricted_dates)
    qualification = timely.qualification_only | timely.qualification_run_id.ne("")
    ensemble = timely.model_role.eq("multi_horizon_ensemble")
    targets = timely.loc[~(restricted | qualification | ensemble)]
    excluded = {
        "late_or_unverified": len(history.observations) - len(timely),
        "restricted": int(restricted.sum()),
        "qualification": int((~restricted & qualification).sum()),
        "ensemble": int((~restricted & ~qualification & ensemble).sum()),
    }
    metrics, _, _ = aggregate_performance(targets, history.model_lineage)
    published = {k: v for k, v in hashes.items() if k != supplement}
    inputs = _verified_inputs(settings, as_of, published, metrics)
    decisions = []
    rolling = f"rolling_{policy.triggers.ic_decline.rolling_window}_ic_mean"
    for decision, row in evaluate_sources(inputs, policy):
        decisions.append(
            {
                "model_id": decision.model_id,
                "model_role": decision.model_role,
                "horizon": decision.horizon,
                "status": decision.status,
                "reasons": list(decision.reasons),
                "observation_sessions": decision.observation_sessions,
                "required_sessions": decision.required_sessions,
                "available_rows": int(row["available_rows"]),
                "observation_rows": int(row["observation_rows"]),
                "alpha_decay_ratio": _finite(row.get("alpha_decay_ratio")),
                rolling: _finite(row.get(rolling)),
            }
        )
    return {
        "as_of": as_of,
        "mode": "ordinary_read_only",
        "decisions": decisions,
        "triggered_count": sum(d["status"] == "TRIGGERED" for d in decisions),
        "requests_created": 0,
        "backlog_rows": history.backlog_rows,
        "adjustment_exclusions": history.adjustment_exclusions,
        "total_rows": len(history.observations),
        "target_rows": len(targets),
        "excluded_rows": excluded,
        "restricted_dates": list(history.restricted_dates),
        "sources": {
            "observation_hashes": hashes,
            "monitor_evidence_hash": inputs.evidence_hash,
            "health_alert_ids": [row["alert_id"] for row in inputs.alerts["alerts"]],
            "excluded_alerts": inputs.alerts_manifest["alert_count"] - len(inputs.alerts["alerts"]),
            "policy_hash": policy.policy_hash,
            "maximum_feature_psi": inputs.health["drift_reference"]["metrics"][
                "maximum_feature_psi"
            ],
        },
        "limitations": [
            "Only ordinary ON_TIME observations with available labels count toward sessions.",
            "Only current model health alerts are used. Portfolio and mixed performance alerts "
            "are excluded.",
            "Diagnostic decisions cannot authorize requests, training or promotion.",
            *(["No eligible trainable model observations."] if not decisions else []),
        ],
    }


def _verified_inputs(
    settings: AppSettings, as_of: str, published: dict[str, str], metrics: pd.DataFrame
) -> RetrainingSources:
    reports = settings.paths.reports.resolve()
    root = reports / "model_monitor" / as_of
    health, _, _, hashes = load_monitor_metrics(reports, as_of)
    monitor = _load_json(root / "manifest.json", "monitor manifest")
    performance = _load_json(root / "performance/manifest.json", "performance manifest")
    sources = monitor.get("source_artifact_hashes")
    if (
        not isinstance(sources, dict)
        or canonical_payload_hash(sources) != monitor.get("source_artifact_hash")
        or performance.get("source_observation_hashes") != published
        or {
            k.removeprefix("observation:"): v
            for k, v in sources.items()
            if k.startswith("observation:")
        }
        != published
        or health.get("as_of") != as_of
        or not health.get("model_id")
        or health["model_id"] != monitor.get("model_id")
        or not monitor.get("feature_hash")
        or health.get("drift_reference") != monitor.get("drift_reference")
        or metrics.loc[metrics.model_id.eq(health["model_id"]), "feature_hash"]
        .ne(monitor["feature_hash"])
        .any()
    ):
        raise DataValidationError("ordinary evaluation monitoring identity mismatch")
    _verify_drift(reports, monitor, health)
    alert_manifest = read_alert_output(root / "alerts")
    alerts = _load_json(root / "alerts/alerts.json", "monitoring alerts")
    source_hash = canonical_payload_hash(hashes)
    if (
        not alert_manifest
        or alert_manifest.get("as_of") != as_of
        or alert_manifest.get("source_artifact_hash") != source_hash
        or alert_manifest.get("source_metrics")
        != [{"path": k, "hash": v} for k, v in sorted(hashes.items())]
        or alert_manifest.get("alert_count") != len(alerts["alerts"])
        or alerts.get("as_of") != as_of
    ):
        raise DataValidationError("ordinary evaluation alert sources differ")
    # A portfolio alert has no model_id and would otherwise target the champion.
    # Reproduce the exact active health candidates with no portfolio or mixed IC inputs.
    rules = configured_rules(settings.monitoring.alerts)
    candidates = evaluate_alerts(
        health=health,
        performance=metrics,
        portfolios=pd.DataFrame(),
        rules=tuple(rule for rule in rules if rule.source == "health"),
        source_artifact_hash=source_hash,
    )
    active = {
        row["alert_id"]: row for row in alerts["alerts"] if row["status"] in {"NEW", "ACTIVE"}
    }
    if active.keys() & candidates.evaluated_alert_ids != {
        item.alert_id for item in candidates.candidates
    }:
        raise DataValidationError("ordinary evaluation health alert population differs")
    selected = []
    for candidate in candidates.candidates:
        row = active.get(candidate.alert_id)
        if (
            not row
            or row["last_seen"] != as_of
            or any(row[key] != value for key, value in asdict(candidate).items())
        ):
            raise DataValidationError("ordinary evaluation health alert differs from monitor")
        selected.append(row)
    evidence = RetrainingEvidence(
        monitor_snapshot=_reference(root / "manifest.json", reports, monitor, as_of),
        performance_observation=_reference(
            root / "performance/manifest.json", reports, performance, as_of
        ),
        alerts=_reference(root / "alerts/manifest.json", reports, alert_manifest, as_of),
    )
    return RetrainingSources(
        as_of,
        monitor,
        health,
        performance,
        metrics,
        alert_manifest,
        {**alerts, "alerts": selected},
        evidence,
        evidence_hash(evidence),
    )


def _verify_drift(reports: Path, monitor: Record, health: Record) -> None:
    """Replay the deployed baseline from sealed samples without invoking a publisher."""
    drift = health.get("drift_reference")
    day = health["as_of"]
    sources = monitor["source_artifact_hashes"]
    if (
        not isinstance(drift, dict)
        or drift.get("implementation") != "frozen_deployment_reference_v1"
        or drift.get("status") != "CURRENT"
        or drift.get("requested_end_date") != day
        or drift.get("measurement_end_date") != day
        or drift.get("feature_hash") != monitor.get("feature_hash")
        or drift.get("manifest_hash") != sources.get("current_drift_manifest")
    ):
        raise DataValidationError("ordinary evaluation lacks current drift evidence")
    _validate_drift_reference(reports, health)
    root = reports / "current_drift"
    path = Path(drift["manifest_path"]).resolve()
    location = path.parent
    if (
        location.parent != root / "measurements"
        or path.name != "manifest.json"
        or (location / "sample.parquet").is_symlink()
    ):
        raise DataValidationError("ordinary evaluation drift measurement outside configured root")
    current, measurement = _read_sample(location)
    features = measurement.get("features")
    identity = dict(
        model_id=health["model_id"], feature_hash=monitor["feature_hash"], features=features
    )
    baseline = root / "references" / canonical_payload_hash(identity)
    if any(p.resolve() != p for p in (baseline / "manifest.json", baseline / "sample.parquet")):
        raise DataValidationError("redirected ordinary evaluation drift input")
    reference, original = _read_sample(baseline)
    hashes = {
        "reference_manifest": file_sha256(baseline / "manifest.json"),
        "reference_sample": original["sample_hash"],
        "measurement_sample": measurement["sample_hash"],
    }
    if (
        not isinstance(features, list)
        or not features
        or any(doc.get(k) != v for doc in (original, measurement) for k, v in identity.items())
        or measurement.get("as_of") != day
        or not isinstance(measurement.get("sources"), dict)
        or not measurement["sources"].get("predictions")
        or any(sources.get(k) != v for k, v in measurement["sources"].items())
        or not isinstance(original.get("as_of"), str)
        or original["as_of"] >= day
        or original["as_of"] != drift.get("reference_start_date")
        or original["as_of"] != drift.get("reference_end_date")
        or len(current) != health.get("prediction_count")
        or hashes != drift.get("metric_artifact_hashes")
        or any(sources.get(f"current_drift:{k}") != v for k, v in hashes.items())
    ):
        raise DataValidationError("ordinary evaluation drift lineage differs")
    for frame, date in ((current, day), (reference, original["as_of"])):
        if (
            not {"trade_date", "ts_code", *features}.issubset(frame)
            or set(frame.trade_date.astype(str)) != {date}
            or frame.ts_code.duplicated().any()
        ):
            raise DataValidationError("ordinary evaluation drift sample keys differ")
    psi, ks, missing = [], [], []
    for feature in features:
        left = pd.to_numeric(reference[feature], errors="coerce")
        right = pd.to_numeric(current[feature], errors="coerce")
        psi.append(population_stability_index(left, right, fit_psi_edges(left, 10)))
        ks.append(ks_statistic(left, right))
        missing.append(abs(float(right.isna().mean() - left.isna().mean())))
    if drift.get("metrics") != {
        "maximum_feature_psi": max(psi),
        "maximum_feature_ks": max((v for v in ks if v is not None), default=None),
        "maximum_missing_ratio_drift": max(missing),
    }:
        raise DataValidationError("ordinary evaluation drift statistics differ")
