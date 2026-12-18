"""End-to-end pinned incident -> qualification -> observation -> monitoring."""

import json
from datetime import datetime

import pandas as pd
import pytest
from tests.test_labels import label_fixture_inputs
from tests.test_shadow_publication_qualification import DAY, decision, fixture, pin, read

from ashare_quant.cli import main
from ashare_quant.config import load_settings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.monitoring.performance.service import PerformanceMonitoringService
from ashare_quant.monitoring.performance_observation.service import PerformanceObservationService
from ashare_quant.monitoring.performance_observation.storage import observation_source_identity
from ashare_quant.monitoring.performance_observation.validation import load_shadow_sources
from ashare_quant.orchestration.lock import production_lock
from ashare_quant.orchestration.publication import guard_publication
from ashare_quant.orchestration.publication_access import report_owner
from ashare_quant.orchestration.scheduler import SchedulerInvocation
from ashare_quant.orchestration.shadow_qualification import propose, review
from ashare_quant.utils.manifest import atomic_write_json


def setup(root, monkeypatch, choice="APPROVE_SHADOW_FOR_OBSERVATION", *, extra_days=()):
    settings, incident = fixture(root, monkeypatch, extra_days=extra_days)
    conf = root / "config.yaml"
    config = read(conf)
    config["paths"]["processed_data"] = str(root / "processed")
    atomic_write_json(conf, config)
    settings = load_settings(conf)
    dates = pd.date_range("20240102", "20240122")
    ParquetDataStore(settings.paths.parquet_store).write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame(
            dict(
                cal_date=dates.strftime("%Y%m%d"),
                exchange="SSE",
                is_open=(dates.weekday < 5).astype(int),
            )
        ),
    )
    for name, frame in label_fixture_inputs().items():
        if name == "trade_cal":
            continue
        folder = (
            settings.paths.processed_data / "universe_daily"
            if name == "universe"
            else settings.paths.parquet_store / name
        )
        folder.mkdir(parents=True)
        frame.replace({"ts_code": {"000007.SZ": "600000.SH"}}).to_parquet(
            folder / "data.parquet", index=False
        )
    p = propose(settings, incident, pin(incident))
    d = dict(decision(p), decision=choice)
    artifact = review(settings, p, pin(p), {"decisions": [d]}) if choice else p
    return settings, artifact, p


def args(root, artifact, day="20240115"):
    return [
        "--config",
        str(root / "config.yaml"),
        "monitor",
        "observation-recovery",
        "--as-of",
        day,
        "--qualification",
        artifact.name + ":" + pin(artifact),
    ]


def test_preview_apply_read_back_and_no_general_waiver(tmp_path, monkeypatch, capsys):
    s, a, _ = setup(tmp_path, monkeypatch)
    cli = args(tmp_path, a)
    output = s.paths.reports / "performance_observation" / "20240115"
    assert main(cli) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["coverage"]["new_mature_rows"] == 6 and not output.exists()
    assert preview["selected_signal_dates"] == [DAY]
    assert main(cli + ["--apply-preview-sha256", "f" * 64]) == 2
    assert not output.exists()
    apply = cli + ["--apply-preview-sha256", preview["preview_sha256"]]
    assert main(apply) == 0
    assert json.loads(capsys.readouterr().out)["published"]
    manifest = read(output / "manifest.json")
    assert manifest["shadow_selection"]["screened"][DAY]["selected"] == 6
    assert manifest["shadow_qualifications"][DAY]["manifest_sha256"] == pin(a)
    assert (
        manifest["shadow_qualifications"][DAY]["decision_hash"]
        == read(a / "summary.json")["decision_hash"]
    )
    assert manifest["shadow_timing"]["counts"]["ON_TIME"] == 6
    old = pin(output)
    assert main(apply) == 2 and pin(output) == old
    monitor = PerformanceMonitoringService(
        reports_root=s.paths.reports,
        config_path=tmp_path / "config.yaml",
        runs_root=s.paths.runs,
        settings=s,
    )
    assert monitor.build("20240115").manifest["row_counts"]["prospective_observations"] == 6
    with pytest.raises(DataValidationError, match="INTEGRITY_CONFLICT"):
        guard_publication(s.paths.reports, s.paths.runs, DAY, allow_skip=True)
    with pytest.raises(DataValidationError, match="INTEGRITY_CONFLICT"):
        load_shadow_sources(
            reports_root=s.paths.reports, runs_root=s.paths.runs, observation_as_of="20240115"
        )
    assert main(args(tmp_path, a, "20240122")) == 0
    later = json.loads(capsys.readouterr().out)
    assert later["coverage"]["previously_observed_rows"] == 6
    assert later["coverage"]["new_mature_rows"] == 4
    assert later["qualification_counts"][DAY] == {"mature": 10, "observed": 6, "selected": 4}
    assert pin(output) == old
    (a / "decisions.json").write_text("{}")
    with pytest.raises(DataValidationError):
        monitor.build("20240115")


@pytest.mark.parametrize("choice", ["", "REJECT_SHADOW", "REQUIRE_MORE_EVIDENCE"])
def test_pending_or_declined_never_admits(tmp_path, monkeypatch, choice):
    s, a, _ = setup(tmp_path, monkeypatch, choice)
    assert main(args(tmp_path, a)) == 2
    assert not (s.paths.reports / "performance_observation").exists()


def test_conflicting_sibling_and_wrong_pin_do_not_select_a_winner(tmp_path, monkeypatch):
    s, a, p = setup(tmp_path, monkeypatch)
    cli = args(tmp_path, a)
    assert main(cli[:-1] + [a.name + ":" + "1" * 64]) == 2
    assert main(cli + cli[-2:]) == 2
    with production_lock(s.paths.runs / ".production.lock"):
        assert main(cli) == 3
    review(s, p, pin(p), {"decisions": [dict(decision(p), decision="REJECT_SHADOW")]})
    assert main(cli) == 2
    assert not (s.paths.reports / "performance_observation").exists()


def test_stale_preview_and_racing_raw_input_block_append(tmp_path, monkeypatch, capsys):
    s, a, _ = setup(tmp_path, monkeypatch)
    cli = args(tmp_path, a)
    assert main(cli) == 0
    digest = json.loads(capsys.readouterr().out)["preview_sha256"]
    path = s.paths.parquet_store / "daily" / "data.parquet"
    prices = pd.read_parquet(path)
    prices["amount"] += 1
    prices.to_parquet(path)
    assert main(cli + ["--apply-preview-sha256", digest]) == 2
    assert "preview changed" in capsys.readouterr().err
    from ashare_quant.monitoring.performance_observation import service

    original = service.build_mature_labels

    def racing(*args, **kwargs):
        result = original(*args, **kwargs)
        prices["amount"] += 1
        prices.to_parquet(path)
        return result

    monkeypatch.setattr(service, "build_mature_labels", racing)
    assert main(cli) == 2
    assert "generation changed" in capsys.readouterr().err
    assert not (s.paths.reports / "performance_observation").exists()


def test_qualified_day_cannot_be_laundered_as_ordinary(tmp_path, monkeypatch, capsys):
    s, a, _ = setup(tmp_path, monkeypatch)
    cli = args(tmp_path, a)
    assert main(cli) == 0
    digest = json.loads(capsys.readouterr().out)["preview_sha256"]
    assert main(cli + ["--apply-preview-sha256", digest]) == 0
    path = s.paths.reports / "performance_observation" / "20240115" / "manifest.json"
    manifest = read(path)
    del manifest["shadow_qualifications"]
    manifest["source_identity_hash"] = observation_source_identity(manifest)
    atomic_write_json(path, manifest)
    assert main(cli[:3] + ["performance-validate", "--as-of", "20240115"]) == 2


def scheduled_invocation(runs, day, *, requested=None):
    invocation = SchedulerInvocation(
        runs_root=runs,
        source="systemd_timer",
        timezone="Asia/Shanghai",
        requested_as_of=requested,
        trigger_time=datetime.fromisoformat(day + "T19:30:01+08:00"),
        service_execution_id="fixture",
        command="ashare-quant pipeline production",
    )
    invocation.resolve(day)
    return {
        "scheduler_invocation_id": invocation.invocation_id,
        **{
            k: invocation.payload[k]
            for k in (
                "invocation_source",
                "timezone",
                "resolved_as_of",
                "scheduler_trigger_time",
                "service_execution_id",
            )
        },
    }


def test_production_opt_in_requires_matching_owner_and_stage(tmp_path, monkeypatch):
    s, a, _ = setup(tmp_path, monkeypatch)
    settings = s.model_copy(
        update={
            "production": s.production.model_copy(
                update={"shadow_observation_qualifications": (a.name + ":" + pin(a),)}
            )
        }
    )
    obs = PerformanceObservationService(
        reports_root=s.paths.reports,
        config_path=tmp_path / "config.yaml",
        runs_root=s.paths.runs,
        label_settings=settings,
        raw_root=s.paths.parquet_store,
        processed_root=s.paths.processed_data,
    )
    day = "20240115"
    with pytest.raises(DataValidationError, match="owner"):
        obs.run(day)
    path = s.paths.runs / day / "owner" / "manifest.json"
    path.parent.mkdir(parents=True)
    run = dict(
        run_id="owner",
        production_run_id="owner",
        as_of=day,
        pipeline_type="production_daily",
        status="running",
        current_stage="monitoring",
    )
    with (
        production_lock(s.paths.runs / ".production.lock") as lock,
        report_owner(lock, s.paths.reports, day, s.paths.runs, "owner"),
    ):
        atomic_write_json(path, run)
        with pytest.raises(DataValidationError, match="OWNER_MISMATCH"):
            obs.run(day)
        atomic_write_json(path, dict(run, current_stage="performance_observation"))
        with pytest.raises(DataValidationError, match="scheduled"):
            obs.run(day)
        for requested in (day, None):
            atomic_write_json(
                path,
                dict(
                    run,
                    current_stage="performance_observation",
                    **scheduled_invocation(s.paths.runs, day, requested=requested),
                ),
            )
            if requested:
                with pytest.raises(DataValidationError, match="scheduled"):
                    obs.run(day)
        assert obs.run(day).observation_rows == 6
        assert obs.run(day).idempotent
        atomic_write_json(path, run)
        monitor = PerformanceMonitoringService(
            reports_root=s.paths.reports,
            config_path=tmp_path / "config.yaml",
            runs_root=s.paths.runs,
            settings=settings,
        )
        assert monitor.build(day).manifest["row_counts"]["prospective_observations"] == 6
