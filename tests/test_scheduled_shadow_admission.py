"""Offline scheduled admission, incremental history and purpose isolation."""

from contextlib import contextmanager
from datetime import datetime

import pandas as pd
import pytest
from tests.test_production_pipeline import (
    FakeMonitoringService,
    FakeRetrainingService,
    make_pipeline,
)
from tests.test_retraining_trigger import AS_OF, H10, retraining_fixture
from tests.test_shadow_observation_recovery import DAY, pin, read, scheduled_invocation, setup
from tests.test_shadow_publication_qualification import ORIGINAL_PRODUCER

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.monitoring.performance.service import PerformanceMonitoringService
from ashare_quant.monitoring.performance_observation import service
from ashare_quant.monitoring.performance_observation.storage import observation_source_identity
from ashare_quant.orchestration import shadow_qualification
from ashare_quant.orchestration.lock import production_lock, release_production_lock
from ashare_quant.orchestration.publication_access import report_owner
from ashare_quant.orchestration.scheduler import ProductionScheduler
from ashare_quant.utils.manifest import atomic_write_json


def scheduled(root, monkeypatch, extra_days=(), limit=8):
    settings, review, _ = setup(root, monkeypatch, extra_days=extra_days)
    settings = settings.model_copy(
        update={
            "production": settings.production.model_copy(
                update={"shadow_observation_qualifications": (review.name + ":" + pin(review),)}
            )
        }
    )
    return service.PerformanceObservationService(
        reports_root=settings.paths.reports,
        runs_root=settings.paths.runs,
        config_path=root / "config.yaml",
        label_settings=settings,
        raw_root=settings.paths.parquet_store,
        processed_root=settings.paths.processed_data,
        batch_signal_dates=limit,
    )


@contextmanager
def owner(obs, day):
    run_id = f"owner-{day}"
    path = obs.runs_root / day / run_id / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        path,
        dict(
            run_id=run_id,
            production_run_id=run_id,
            as_of=day,
            pipeline_type="production_daily",
            status="running",
            current_stage="performance_observation",
            **scheduled_invocation(obs.runs_root, day),
        ),
    )
    with (
        production_lock(obs.runs_root / ".production.lock") as lock,
        report_owner(lock, obs.reports_root, day, obs.runs_root, run_id),
    ):
        yield


def monitor(obs, day):
    return PerformanceMonitoringService(
        reports_root=obs.reports_root,
        config_path=obs.config_path,
        runs_root=obs.runs_root,
        settings=obs.label_settings,
    ).build(day)


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "cf501b1"])
@pytest.mark.parametrize("busy", [False, True], ids=["free", "wait-for-update"])
def test_timer_to_closed_loop_and_monitor_reader(tmp_path, monkeypatch, legacy, busy):
    pipeline, _ = make_pipeline(tmp_path)
    with monkeypatch.context() as producer_patch:
        if legacy:
            producer_patch.setattr(shadow_qualification, "_producer", lambda: ORIGINAL_PRODUCER)
        obs = scheduled(tmp_path, monkeypatch)

    class Monitor(FakeMonitoringService):
        def run(self, as_of):
            assert monitor(obs, as_of).manifest["row_counts"]["prospective_observations"] == 6
            return super().run(as_of)

    pipeline.performance_observation = obs
    pipeline.monitoring = Monitor(obs.reports_root)
    pipeline.retraining = FakeRetrainingService(fail=False)
    scheduler = ProductionScheduler(
        settings=obs.label_settings,
        raw_store=obs.raw_store,
        pipeline=pipeline,
        reports_root=obs.reports_root,
        runs_root=obs.runs_root,
        now=lambda: datetime.fromisoformat("2024-01-15T19:31:00+08:00"),
    )
    monkeypatch.setenv("INVOCATION_ID", "timer-fixture")
    if busy:
        with production_lock(pipeline.lock_path, command="ashare-quant data update") as held:
            scheduler._sleeper = lambda _: release_production_lock(held)
            result = scheduler.run(None, invocation_source="systemd_timer")
            assert held.released
        assert read(result.invocation_manifest)["lock_wait"]["retries"] == 1
    else:
        result = scheduler.run(None, invocation_source="systemd_timer")
    assert result.status == "success", result
    receipt = read(obs.reports_root / "20240115" / "closed_loop_manifest.json")
    stages = {stage["name"]: stage for stage in receipt["stages"]}
    observation = stages["performance_observation"]
    assert observation["status"] == "success", observation
    assert observation["metrics"]["screened"][DAY]["selected"] == 6
    assert stages["monitoring"]["status"] == "success"
    blocked = stages["retraining_evaluation"]["metrics"]
    assert blocked["component_status"] == "failed"
    assert "OBSERVATION_ONLY" in blocked["error"]
    assert not list(tmp_path.rglob("training_request.json"))


def test_scheduled_receipt_and_empty_followup(tmp_path, monkeypatch):
    pipeline, _ = make_pipeline(tmp_path)
    obs = scheduled(tmp_path, monkeypatch)
    pipeline.performance_observation = obs
    day = "20240115"
    with owner(obs, day):
        state = {}
        stage = pipeline._observe_performance(day, state)
        assert stage.metrics["screened"][DAY]["selected"] == 6
        assert stage.metrics["cumulative_timing"]["ON_TIME"] == 6
        assert stage.metrics["prospective_available"] <= 6
        assert stage.metrics["memory_end"]
        first = obs.run(day)
        assert first.idempotent
    digest = pin(first.output_dir)
    with owner(obs, "20240116"):
        state = {"monitor_run_id": "monitor"}
        stage = pipeline._observe_performance("20240116", state)
        assert stage.metrics["screened"][DAY]["selected"] == 0
        assert stage.metrics["coverage"]["new_mature_rows"] == 0
        assert stage.metrics["coverage"]["backlog_rows"] == 0
        assert stage.metrics["cumulative_timing"]["ON_TIME"] == 6
        with pytest.raises(DataValidationError, match="OBSERVATION_ONLY"):
            pipeline._retraining("20240116", state)
    assert pin(first.output_dir) == digest
    assert monitor(obs, "20240116").manifest["row_counts"]["prospective_observations"] == 6
    with owner(obs, "20240122"):
        result = obs.run("20240122")
        assert result.observation_rows == 4
        assert read(result.manifest_path)["shadow_selection"]["screened"][DAY]["observed"] == 6


def test_scheduled_input_race_or_invalid_aggregate_blocks_publication(tmp_path, monkeypatch):
    from ashare_quant.monitoring.performance import aggregation

    obs = scheduled(tmp_path, monkeypatch)
    day = "20240115"
    dst = obs.reports_root / "performance_observation" / day
    raw = obs.raw_store.root / "daily" / "data.parquet"
    original = service.build_mature_labels

    def race(*args, **kwargs):
        rows = original(*args, **kwargs)
        prices = pd.read_parquet(raw)
        prices["amount"] += 1
        prices.to_parquet(raw)
        return rows

    def failed(*args):
        raise DataValidationError("aggregation failed")

    with owner(obs, day):
        with monkeypatch.context() as patch:
            patch.setattr(service, "build_mature_labels", race)
            with pytest.raises(DataValidationError, match="generation changed"):
                obs.run(day)
        assert not dst.exists()
        monkeypatch.setattr(aggregation, "aggregate_performance", failed)
        with pytest.raises(DataValidationError, match="aggregation failed"):
            obs.run(day)
        assert not dst.exists()


def test_no_backdating_or_oversized_batch(tmp_path, monkeypatch):
    obs = scheduled(tmp_path, monkeypatch, limit=9)
    with owner(obs, "20240116"):
        with pytest.raises(DataValidationError, match="bounded"):
            obs.run("20240116")
        obs.batch_signal_dates = 8
        obs.run("20240116")
    with owner(obs, "20240115"):
        with pytest.raises(DataValidationError, match="later cutoff"):
            obs.run("20240115")


def test_oldest_pending_first_and_screened_does_not_mean_consumed(tmp_path, monkeypatch):
    obs = scheduled(
        tmp_path,
        monkeypatch,
        extra_days=[
            ("20240104", "2024-01-04T11:30:00+00:00"),
        ],
        limit=1,
    )
    with owner(obs, "20240115"):
        first = obs.run("20240115")
    earlier = read(first.manifest_path)
    assert earlier["shadow_selection"]["screened"][DAY]["selected"] == 0
    assert "shadow_qualifications" not in earlier
    assert earlier["coverage"]["backlog_rows"] == 6
    assert set(pd.read_parquet(first.output_dir / "observation.parquet").signal_date) == {
        "20240104"
    }
    with owner(obs, "20240116"):
        second = obs.run("20240116")
    batch = read(second.manifest_path)
    assert batch["coverage"]["backlog_rows"] == 0
    assert batch["coverage"]["new_mature_rows"] == earlier["coverage"]["backlog_rows"]
    assert batch["shadow_selection"]["screened"][DAY]["selected"] == 6
    assert monitor(obs, "20240116").manifest["row_counts"]["observations"] == 12
    earlier["shadow_selection"]["screened"][DAY]["decision_hash"] = "f" * 64
    earlier["source_identity_hash"] = observation_source_identity(earlier)
    atomic_write_json(first.manifest_path, earlier)
    with pytest.raises(DataValidationError, match="counts or pins"):
        monitor(obs, "20240116")


def test_rehashed_empty_prefix_count_must_reconcile(tmp_path, monkeypatch):
    obs = scheduled(tmp_path, monkeypatch)
    with owner(obs, "20240115"):
        obs.run("20240115")
    with owner(obs, "20240116"):
        second = obs.run("20240116")
    receipt = read(second.manifest_path)
    receipt["shadow_selection"]["screened"][DAY].update(observed=0, mature=0)
    receipt["source_identity_hash"] = observation_source_identity(receipt)
    atomic_write_json(second.manifest_path, receipt)
    with pytest.raises(DataValidationError, match="observation history"):
        monitor(obs, "20240116")


def test_mixed_batch_retains_late_but_scopes_qualified_rows(tmp_path, monkeypatch):
    obs = scheduled(
        tmp_path,
        monkeypatch,
        extra_days=[
            ("20240108", "2024-01-08T11:30:00+00:00"),
            ("20240109", "2024-01-10T01:30:00+00:00"),
        ],
    )
    day = "20240117"
    with owner(obs, day):
        batch = obs.run(day)
    built = monitor(obs, day)
    assert built.manifest["shadow_timing"]["counts"] == {"ON_TIME": 12, "LATE": 6, "UNVERIFIED": 0}
    assert built.manifest["row_counts"]["prospective_observations"] == 12
    from ashare_quant.monitoring.performance_observation.storage import read_ordinary_observations

    frame, _ = read_ordinary_observations(batch.output_dir, settings=obs.label_settings)
    assert set(frame.signal_date) == {"20240108"}
    assert len(frame) == 6
    from ashare_quant.retraining.orchestration.stages import track_prospective_observations

    progress = track_prospective_observations(
        reports_root=obs.reports_root,
        runs_root=obs.runs_root,
        settings=obs.label_settings,
        model_id="champion-1",
        horizon=5,
        training_run_id="unrelated",
        validation_run_id="unrelated",
        required_sessions=1,
    )
    assert progress.mature_sessions == 0
    with pytest.raises(DataValidationError):
        read_ordinary_observations(batch.output_dir, settings=None)
    payload = read(batch.manifest_path)
    payload["shadow_selection"]["screened"][DAY]["decision_hash"] = "c" * 64
    payload["source_identity_hash"] = observation_source_identity(payload)
    atomic_write_json(batch.manifest_path, payload)
    with pytest.raises(DataValidationError):
        read_ordinary_observations(batch.output_dir, settings=obs.label_settings)


@pytest.mark.parametrize("kind", ["backlog", "consumed", "earlier"])
def test_no_automatic_or_manual_trigger_from_restricted_history(tmp_path, kind):
    trigger = retraining_fixture(tmp_path, h10_alpha=0.1)
    root = trigger.reports_root
    monitor_dir = root / "model_monitor" / AS_OF
    path = monitor_dir / "performance" / "manifest.json"
    performance = read(path)
    day = AS_OF if kind != "earlier" else "20250102"
    source = root / "performance_observation" / day / "manifest.json"
    batch = read(root / "performance_observation" / AS_OF / "manifest.json")
    batch["observation_as_of"] = day
    batch["coverage"] = {"backlog_rows": int(kind == "backlog")}
    if kind != "backlog":
        batch["shadow_qualifications"] = {DAY: {"artifact_id": "restricted"}}
    atomic_write_json(source, batch)
    performance["source_observation_hashes"][day] = canonical_payload_hash(
        {"manifest": batch, "manifest_file_sha256": file_sha256(source)}
    )
    atomic_write_json(path, performance)
    parent = read(monitor_dir / "manifest.json")
    parent["monitor_metric_file_hashes"]["performance_manifest"] = file_sha256(path)
    atomic_write_json(monitor_dir / "manifest.json", parent)
    with pytest.raises(DataValidationError, match="OBSERVATION_ONLY|backlog"):
        trigger.evaluate(AS_OF)
    with pytest.raises(DataValidationError, match="OBSERVATION_ONLY|backlog"):
        trigger.create_request(as_of=AS_OF, model_id=H10)
    assert not list(root.rglob("training_request.json"))


def test_missing_service_execution_id_on_both_receipts_is_not_a_timer(tmp_path, monkeypatch):
    obs = scheduled(tmp_path, monkeypatch)
    day = "20240115"
    with owner(obs, day):
        path = obs.runs_root / day / f"owner-{day}" / "manifest.json"
        run = read(path)
        receipt = obs.runs_root / "scheduler" / day / (run["scheduler_invocation_id"] + ".json")
        for target in (path, receipt):
            atomic_write_json(target, dict(read(target), service_execution_id=None))
        with pytest.raises(DataValidationError, match="scheduled"):
            obs.run(day)
    assert not (obs.reports_root / "performance_observation" / day).exists()


def test_locked_pipeline_uses_read_only_service_without_making_requests(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from ashare_quant.retraining import ordinary
    from ashare_quant.retraining.service import RetrainingTriggerService

    pipeline, _ = make_pipeline(tmp_path)
    obs = scheduled(tmp_path, monkeypatch)
    pipeline.performance_observation = obs
    pipeline.retraining = RetrainingTriggerService(
        reports_root=obs.reports_root,
        config_path=obs.config_path,
        policy_path=Path("config/retraining_policy.yaml"),
    )

    def health(settings, as_of, published, metrics):
        # Only health is synthetic. Use the actual loader, lock, filters and evaluator.
        assert set(published) == {as_of} and metrics.empty
        return SimpleNamespace(
            performance_metrics=metrics,
            evidence_hash="a" * 64,
            alerts={"alerts": []},
            alerts_manifest={"alert_count": 0},
            health={"drift_reference": {"metrics": {"maximum_feature_psi": 0.01}}},
        )

    monkeypatch.setattr(ordinary, "_verified_inputs", health)
    day = "20240115"
    with owner(obs, day):
        state = {"monitor_run_id": "monitor"}
        pipeline._observe_performance(day, state)
        result = pipeline._retraining(day, state)
    assert result.status == "success"
    assert result.metrics["mode"] == "ordinary_read_only"
    assert result.metrics["requests_created"] == 0
    assert result.metrics["excluded_rows"]["restricted"] == 6
    assert "OBSERVATION_ONLY" in result.metrics["request_blocker"]
    assert not list(tmp_path.rglob("training_request.json"))
