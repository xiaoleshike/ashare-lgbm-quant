from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from tests.test_monitoring import AS_OF, MODEL_ID, monitoring_fixture

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring.current_drift import measure_current_drift
from ashare_quant.monitoring.performance.loader import load_observation_sources
from ashare_quant.retraining import ordinary
from ashare_quant.retraining.configuration import ObservationRequirements, RetrainingPolicy


def _fixture(tmp_path, monkeypatch, *, drift=True, mixed_decay=False):
    service, _ = monitoring_fixture(tmp_path)
    service.current_drift = True

    def measure(settings, sources, predictions, reports):
        def sample(day, values):
            return measure_current_drift(
                predictions[["trade_date", "ts_code"]].assign(trade_date=day, x=values),
                features=("x",),
                model_id=sources.model_id,
                feature_hash=sources.feature_hash,
                as_of=day,
                root=reports / "current_drift",
                source_hashes=sources.source_hashes,
            )

        sample("20240102", [1.0, 2.0])
        return sample(AS_OF, [10.0, 11.0] if drift else [1.0, 2.0])

    monkeypatch.setattr("ashare_quant.monitoring.service.build_current_drift", measure)
    if mixed_decay:
        # Exercise publication with a mixed-population alert the ordinary sample lacks.
        build = service.performance_service.build

        def mixed_performance(as_of):
            published = build(as_of)
            published.metrics["alpha_decay_ratio"] = 0.1
            return published

        monkeypatch.setattr(service.performance_service, "build", mixed_performance)
    root = service.run(AS_OF).output_dir
    verified = load_observation_sources(service.settings.paths.reports, AS_OF)
    history = SimpleNamespace(
        source_hashes=dict(verified.source_hashes),
        model_lineage=verified.model_lineage,
        observations=verified.observations,
        prospective=verified.prospective,
        restricted_dates=(),
        backlog_rows=0,
        adjustment_exclusions=0,
    )

    def load(reports_root, as_of, *, settings, runs_root, include_supplement):
        assert settings is service.settings and as_of == AS_OF
        assert reports_root == tmp_path / "reports" and runs_root == tmp_path / "runs"
        assert include_supplement == (AS_OF + "+supplement" in history.source_hashes)
        return history

    monkeypatch.setattr(ordinary, "load_observation_sources", load)

    def evaluate(*, required=1, supplement=False):
        return ordinary.evaluate_ordinary(
            settings=service.settings,
            as_of=AS_OF,
            policy=RetrainingPolicy(
                minimum_observation_sessions=ObservationRequirements(h5=required)
            ),
            include_supplement=supplement,
        )

    return evaluate, history, root


def test_ordinary_evaluation_reaggregates_only_eligible_rows(tmp_path, monkeypatch):
    evaluate, history, _ = _fixture(tmp_path, monkeypatch)
    good = history.prospective
    restricted = good.assign(signal_date="20231219", future_excess_ret=[-5.0, 3.0])
    qualification = good.assign(
        signal_date="20231218", qualification_only=True, qualification_run_id="fixture"
    )
    unavailable = good.assign(
        signal_date="20231215", label_status="adjustment_conflict", future_excess_ret=None
    )
    history.restricted_dates = ("20231219",)
    history.adjustment_exclusions = 2
    history.source_hashes[AS_OF + "+supplement"] = "f" * 64
    history.prospective = pd.concat(
        [
            good,
            restricted,
            qualification,
            unavailable,
            good.assign(model_role="multi_horizon_ensemble", model_id="ensemble"),
        ],
        ignore_index=True,
    )
    history.observations = pd.concat(
        [history.prospective, good.assign(signal_date="20231214")], ignore_index=True
    )

    def inventory():
        return {p: file_sha256(p) for p in tmp_path.rglob("*") if p.is_file()}

    original = inventory()
    result = evaluate(supplement=True)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["triggered_count"] == 1 and result["requests_created"] == 0
    assert result["decisions"] == [
        dict(
            model_id=MODEL_ID,
            model_role="champion",
            horizon=5,
            status="TRIGGERED",
            reasons=["feature_drift", "critical_alert"],
            observation_sessions=1,
            required_sessions=1,
            available_rows=2,
            observation_rows=4,
            rolling_60_ic_mean=pytest.approx(1),
            alpha_decay_ratio=pytest.approx(1),
        )
    ]
    assert result["target_rows"] == 4 and result["total_rows"] == 12
    assert result["excluded_rows"] == dict(
        late_or_unverified=2, restricted=2, qualification=2, ensemble=2
    )
    assert result["adjustment_exclusions"] == 2
    assert result["sources"]["observation_hashes"] == history.source_hashes
    assert evaluate(required=2, supplement=True)["decisions"][0]["status"] == (
        "INSUFFICIENT_OBSERVATIONS"
    )
    assert inventory() == original


def test_ordinary_evaluation_excludes_account_and_mixed_alerts(tmp_path, monkeypatch):
    evaluate, history, root = _fixture(tmp_path, monkeypatch, drift=False, mixed_decay=True)
    alerts = json.loads((root / "alerts/alerts.json").read_text())["alerts"]
    assert any(row["portfolio_id"] and row["severity"] == "CRITICAL" for row in alerts)
    assert any(
        row["alert_type"] == "model_alpha_decay" and row["severity"] == "CRITICAL" for row in alerts
    )
    result = evaluate()
    assert result["decisions"][0]["status"] == "NO_ACTION_REQUIRED"
    assert result["sources"]["excluded_alerts"] == len(alerts)
    history.restricted_dates = tuple(history.prospective.signal_date.unique())
    assert evaluate()["decisions"] == []


def test_ordinary_evaluation_preserves_missing_labels_and_separate_session_counts(
    tmp_path, monkeypatch
):
    evaluate, history, _ = _fixture(tmp_path, monkeypatch, drift=False)
    original = history.prospective
    challenger = original.assign(
        model_role="challenger_h10",
        model_id="h10",
        model_origin="research_challenger",
        horizon=10,
        future_excess_ret=[-0.01, 0.03],
    )
    history.model_lineage["h10"] = {**history.model_lineage[MODEL_ID], "model_id": "h10"}
    history.observations = history.prospective = pd.concat(
        [original, challenger], ignore_index=True
    )
    first, second = evaluate()["decisions"]
    assert first["status"] == "NO_ACTION_REQUIRED"
    assert second["model_id"] == "h10"
    assert second["status"] == "INSUFFICIENT_OBSERVATIONS"
    assert second["observation_sessions"] == 1 and second["required_sessions"] == 60
    history.prospective = original.assign(
        label_status="missing_entry_price", future_excess_ret=None
    )
    history.observations = history.prospective
    (decision,) = evaluate()["decisions"]
    assert decision["observation_sessions"] == 0
    assert decision["status"] == "INSUFFICIENT_OBSERVATIONS"


@pytest.mark.parametrize("backlog", [None, 1, False])
def test_ordinary_evaluation_requires_zero_backlog(tmp_path, monkeypatch, backlog):
    evaluate, history, _ = _fixture(tmp_path, monkeypatch)
    history.backlog_rows = backlog
    with pytest.raises(DataValidationError, match="zero backlog"):
        evaluate()


def test_ordinary_evaluation_revalidates_original_batch_before_filtering(tmp_path):
    service, _ = monitoring_fixture(tmp_path)
    service.run(AS_OF)
    args = dict(settings=service.settings, as_of=AS_OF, policy=RetrainingPolicy())
    # The legacy bundle is readable but carries no backlog receipt.
    with pytest.raises(DataValidationError, match="zero backlog"):
        ordinary.evaluate_ordinary(**args)
    batch = service.settings.paths.reports / "performance_observation" / AS_OF
    (batch / "observation.parquet").write_bytes(b"changed")
    with pytest.raises(DataValidationError, match="Parquet hash mismatch"):
        ordinary.evaluate_ordinary(**args)


def test_ordinary_evaluation_binds_published_sources(tmp_path, monkeypatch):
    evaluate, history, _ = _fixture(tmp_path, monkeypatch)
    history.source_hashes[AS_OF] = "1" * 64
    with pytest.raises(DataValidationError, match="monitoring identity"):
        evaluate()
    history.source_hashes.clear()
    with pytest.raises(DataValidationError, match="same-day observations"):
        evaluate()


@pytest.mark.parametrize("component", ["health", "reference", "measurement", "alerts"])
def test_ordinary_evaluation_verifies_metric_evidence(tmp_path, monkeypatch, component):
    evaluate, _, root = _fixture(tmp_path, monkeypatch)
    health = root / "health.json"
    sample = Path(json.loads(health.read_text())["drift_reference"]["manifest_path"]).parent
    if component == "health":
        health.write_text("{}")
    elif component == "measurement":
        (sample / "sample.parquet").write_bytes(b"changed")
    elif component == "reference":
        (reference,) = (sample.parents[1] / "references").glob("*/sample.parquet")
        reference.write_bytes(b"changed")
    else:
        # Preserve the ordinary file digest checks so health rule replay is also exercised.
        path = root / "alerts/alerts.json"
        payload = json.loads(path.read_text())
        for row in payload["alerts"]:
            if row["alert_type"] == "feature_drift":
                row["metric_value"] = 0
        path.write_text(json.dumps(payload))
        manifest = root / "alerts/manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    **json.loads(manifest.read_text()),
                    "alerts_file_sha256": file_sha256(path),
                }
            )
        )
    with pytest.raises(DataValidationError, match="hash mismatch|integrity|health alert"):
        evaluate()
