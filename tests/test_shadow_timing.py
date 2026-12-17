"""Regression at the automatic producer and formal consumer boundary."""

import json

import pytest
from tests.test_observation_monitor_chain import _chain

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.monitoring.performance.service import PerformanceMonitoringService
from ashare_quant.utils.manifest import atomic_write_json


def _monitor(service):
    return PerformanceMonitoringService(
        reports_root=service.reports_root, config_path=service.config_path
    )


def test_late_source_is_retained_but_never_counts_as_a_session(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch, late=True)
    batch = service.run(dates[7])
    metrics = json.loads((batch.output_dir / "metrics.json").read_text())
    assert batch.observation_rows == 12
    assert metrics["available_rows"] == 6
    assert {r["signal_date"] for r in metrics["daily"]} == {dates[1]}
    assert service.run(dates[7]).idempotent
    assert service.run(dates[8]).observation_rows == 0
    second = service.run(dates[11])
    assert second.observation_rows == 4
    built = _monitor(service).build(dates[11])
    assert built.metrics.sessions.tolist() == [1, 1, 1]
    assert built.manifest["shadow_timing"]["counts"] == {"ON_TIME": 6, "LATE": 10, "UNVERIFIED": 0}
    assert json.loads(second.manifest_path.read_text())["coverage"]["backlog_rows"] == 0


def test_unverified_does_not_count(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch, days=1)
    path = next((tmp_path / "runs").glob("*/run-*/manifest.json"))
    run = json.loads(path.read_text())
    run["stages"] = []
    atomic_write_json(path, run)
    service.run(dates[6])
    built = _monitor(service).build(dates[6])
    assert built.metrics.empty
    assert built.manifest["shadow_timing"]["counts"]["UNVERIFIED"] == 6


def test_timing_must_be_revalidated_on_read(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch, days=1)
    service.run(dates[6])
    path = next((tmp_path / "runs").glob("*/run-*/manifest.json"))
    run = json.loads(path.read_text())
    run["stages"][0]["end_time"] = "2024-01-05T07:55:00+00:00"
    atomic_write_json(path, run)
    with pytest.raises(DataValidationError, match="SHADOW_TIMING"):
        _monitor(service).build(dates[6])


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("2024-01-06T16:00:00+08:00", "ON_TIME"),
        ("2024-01-08T01:29:59.999999Z", "ON_TIME"),
        ("2024-01-08T09:30:00+08:00", "LATE"),
        ("2024-01-09T09:00:00+08:00", "LATE"),
    ],
)
def test_friday_signal_cutoff_and_manual_rerun(tmp_path, monkeypatch, timestamp, expected):
    srv, dates = _chain(tmp_path, monkeypatch, days=1, first_at=timestamp)
    assert dates[:2] == ("20240105", "20240108")
    result = srv.run(dates[6])
    frozen = result.manifest_path.read_bytes()
    atomic_write_json(
        srv.reports_root / dates[0] / "production_summary.json",
        {"run_id": "replacement", "completed_time": "2025-06-01T12:00:00Z"},
    )
    audit = _monitor(srv).build(dates[6]).manifest["shadow_timing"]
    assert audit["counts"][expected] == 6
    assert result.manifest_path.read_bytes() == frozen


def test_downgraded_shadow_clock_cannot_use_older_champion_time(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch, days=1, late=True)
    path = service.reports_root / "shadow_predictions" / dates[0] / "manifest.json"
    data = json.loads(path.read_text())
    data["execution_generated_at"] = "2024-01-05T19:00:00+08:00"
    atomic_write_json(path, data)
    with pytest.raises(DataValidationError, match="publication hash"):
        service.run(dates[6])
    assert not (service.reports_root / "performance_observation" / dates[6]).exists()


def test_legacy_frozen_batch_keeps_late_rows_without_metric_credit(tmp_path, monkeypatch):
    from ashare_quant.monitoring.performance_observation.storage import observation_source_identity

    service, dates = _chain(tmp_path, monkeypatch, late=True)
    result = service.run(dates[7])
    data = json.loads(result.manifest_path.read_text())
    del data["shadow_timing"]
    data["source_identity_hash"] = observation_source_identity(data)
    atomic_write_json(result.manifest_path, data)
    files = {p: p.read_bytes() for p in result.output_dir.rglob("*") if p.is_file()}
    built = _monitor(service).build(dates[7])
    assert built.manifest["row_counts"]["observations"] == 12
    assert built.manifest["row_counts"]["prospective_observations"] == 6
    assert built.metrics.sessions.tolist() == [1, 1, 1]
    assert all(p.read_bytes() == v for p, v in files.items())


def test_empty_batch_pins_precontract_history_timing(tmp_path, monkeypatch):
    from ashare_quant.monitoring.performance_observation.storage import observation_source_identity

    service, dates = _chain(tmp_path, monkeypatch, days=1)
    batch = service.run(dates[6])
    old = json.loads(batch.manifest_path.read_text())
    del old["shadow_timing"]
    old["source_identity_hash"] = observation_source_identity(old)
    atomic_write_json(batch.manifest_path, old)
    assert service.run(dates[7]).observation_rows == 0
    assert len(_monitor(service).build(dates[7]).metrics) == 3

    # A later edit cannot retroactively remove an original timing witness.
    path = next((tmp_path / "runs").glob("*/run-*/manifest.json"))
    atomic_write_json(path, {**json.loads(path.read_text()), "stages": []})
    with pytest.raises(DataValidationError, match="cumulative timing"):
        _monitor(service).build(dates[7])
    with pytest.raises(DataValidationError, match="cumulative timing"):
        service.run(dates[8])


def test_rehashed_classification_is_not_a_receipt(tmp_path, monkeypatch):
    from ashare_quant.monitoring.performance_observation.storage import observation_source_identity
    from ashare_quant.monitoring.performance_observation.timing import _summarize

    service, dates = _chain(tmp_path, monkeypatch, late=True)
    result = service.run(dates[7])
    data = json.loads(result.manifest_path.read_text())
    rec = data["shadow_timing"]["records"]
    rec[0]["status"] = "ON_TIME"
    data["shadow_timing"] = _summarize(rec)
    data["source_identity_hash"] = observation_source_identity(data)
    atomic_write_json(result.manifest_path, data)
    with pytest.raises(DataValidationError, match="SHADOW_TIMING_CONFLICT"):
        _monitor(service).build(dates[7])
