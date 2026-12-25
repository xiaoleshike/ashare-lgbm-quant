"""Real sealed fixture, reviewed Shadow recovery, diagnostic-only consumer."""

import json
import shutil
from dataclasses import replace

import pandas as pd
import pytest
from tests import test_monitoring
from tests.publication_fixture import legacy_receipt
from tests.test_shadow_observation_recovery import args, pin, read, setup

from ashare_quant.cli import main
from ashare_quant.config import load_settings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring import historical_supplement as supplement
from ashare_quant.monitoring.current_drift import measure_current_drift
from ashare_quant.orchestration.closed_loop import (
    closed_loop_stages_from_run,
    publish_closed_loop_manifest,
)
from ashare_quant.orchestration.lock import ProductionLockError, production_lock
from ashare_quant.orchestration.publication_seal import DAILY_REPORTS
from ashare_quant.research.agent.collector import allowed_source_paths
from ashare_quant.retraining.sources import load_retraining_sources
from ashare_quant.utils.manifest import atomic_write_json, config_hash

DAY = "20240115"
RUN = "monitor-input-run"


@pytest.fixture
def recovered(tmp_path, monkeypatch, capsys):
    settings, review, _ = setup(tmp_path, monkeypatch)
    reports = settings.paths.reports
    config = tmp_path / "config.yaml"
    staging = tmp_path / "fixture"
    staging.mkdir()
    monkeypatch.setattr(test_monitoring, "AS_OF", DAY)
    service, _ = test_monitoring.monitoring_fixture(staging)
    shutil.copytree(staging / "paper", settings.paths.paper_trading, dirs_exist_ok=True)
    atomic_write_json(
        config,
        {**read(config), "paper_trading": service.settings.paper_trading.model_dump(mode="json")},
    )
    settings = load_settings(config)
    cli = args(tmp_path, review)
    assert main(cli) == 0
    preview = json.loads(capsys.readouterr().out)
    assert main([*cli, "--apply-preview-sha256", preview["preview_sha256"]]) == 0
    capsys.readouterr()

    folder = reports / DAY
    shutil.copytree(staging / "reports" / DAY, folder)
    legacy_receipt(tmp_path, DAY)
    digest = config_hash(config)
    prediction = {**read(folder / "manifest.json"), "config_hash": digest}
    atomic_write_json(folder / "manifest.json", prediction)
    candidates = folder / "candidates_manifest.json"
    atomic_write_json(
        candidates, {**read(candidates), "config_hash": digest, "prediction_manifest": prediction}
    )
    features = {"config_hash": digest, "requested_end_date": DAY}
    atomic_write_json(settings.paths.processed_data / "features_daily/_manifest.json", features)
    sample = pd.read_parquet(folder / "predictions.parquet")[["trade_date", "ts_code"]].assign(
        x=[1.0, 2.0]
    )
    monkeypatch.setattr(supplement, "load_current_sample", lambda *_: (sample, ("x",)))
    measure_current_drift(
        sample.assign(trade_date="20240112", x=[0.1, 0.2]),
        features=("x",),
        model_id=test_monitoring.MODEL_ID,
        feature_hash=test_monitoring.FEATURE_HASH,
        root=reports / "current_drift",
        as_of="20240112",
        source_hashes={},
    )
    paper = reports / "paper_trading_daily" / DAY
    paper.mkdir(parents=True)
    (paper / "report.md").write_text("fixture")
    atomic_write_json(paper / "summary.json", {})
    (folder / "summary.json").write_text("{}")
    files = {name: [str(folder / p) for p in group] for name, group in DAILY_REPORTS.items()}
    files["paper_trading_daily"] = [str(paper / n) for n in ("report.md", "summary.json")]
    path = folder / "production_summary.json"
    atomic_write_json(
        path, {**read(path), "artifacts": [p for fileset in files.values() for p in fileset]}
    )
    stages = [
        dict(name=k, status="success", result=dict(artifact_paths=v, metrics={}))
        for k, v in files.items()
    ]
    stages.extend(
        [
            dict(name="shadow_prediction", status="success"),
            dict(
                name="features_build",
                status="success",
                result=dict(metrics=dict(artifact_manifest=features)),
            ),
            *(
                dict(name=n, status="warning", result=dict(metrics=dict(component_status="failed")))
                for n in ("monitoring", "performance_observation")
            ),
        ]
    )
    run = settings.paths.runs / DAY / RUN / "manifest.json"
    atomic_write_json(
        run, {**read(run), "resolved_as_of": DAY, "production_run_id": RUN, "stages": stages}
    )
    receipt, identity = publish_closed_loop_manifest(
        reports_root=reports,
        as_of=DAY,
        production_run_id=RUN,
        component_ids={"monitor_run_id": None},
        stages=closed_loop_stages_from_run(run),
        created_at="2024-01-15T19:31:00+08:00",
    )
    stages.append(
        dict(
            name="publish_closed_loop_manifest",
            status="success",
            result=dict(metrics=dict(closed_loop_id=identity), artifact_paths=[str(receipt)]),
        )
    )
    atomic_write_json(run, {**read(run), "stages": stages})
    request = supplement.RecoveryInputs(
        DAY, RUN, file_sha256(receipt), pin(reports / "performance_observation" / DAY)
    )
    return settings, config, request


def test_cli_recovery_preserves_seal_ledgers_drift_and_alerts(recovered, capsys):
    settings, config, pins = recovered
    root = settings.paths.reports

    def inventory():
        return {
            p: file_sha256(p)
            for folder in (root, settings.paths.paper_trading, settings.paths.runs)
            for p in folder.rglob("*")
            if p.is_file() and "historical_monitor_supplements" not in p.parts
        }

    before = inventory()
    cli = ["--config", str(config), "monitor"]
    assert (
        main(
            [
                *cli,
                "historical-supplement",
                "--as-of",
                DAY,
                "--run-id",
                RUN,
                "--receipt-sha256",
                pins.receipt_sha256,
                "--observation-manifest-sha256",
                pins.observation_manifest_sha256,
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    out = supplement.publish_supplement(*recovered)
    assert str(out) == result["artifact"]
    summary = read(out / "summary.json")
    assert summary["scope"] == "RETROSPECTIVE_ONLY" and not summary["alert_lifecycle_updated"]
    assert summary["row_counts"]["prospective_observations"] == 6
    assert summary["portfolios"] == 2 and not summary["execution_authorized"]
    assert not any(p.is_relative_to(out) for p in allowed_source_paths(root, DAY))
    with pytest.raises(DataValidationError, match="monitor manifest is missing"):
        load_retraining_sources(root, DAY)
    atomic_write_json(settings.paths.processed_data / "features_daily/_manifest.json", {})
    assert (
        main(
            [
                *cli,
                "historical-supplement-validate",
                "--artifact",
                str(out),
                "--manifest-sha256",
                result["manifest_sha256"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["validation"] == "PASS"
    with pytest.raises(DataValidationError, match="generation"):
        supplement.publish_supplement(*recovered)
    assert before == inventory()


def test_pins_lock_and_live_output_block_recovery(recovered):
    settings, config, pins = recovered
    with (
        production_lock(settings.paths.runs / ".production.lock"),
        pytest.raises(ProductionLockError),
    ):
        supplement.publish_supplement(*recovered)
    for change in (
        dict(run_id="wrong"),
        dict(receipt_sha256="0" * 64),
        dict(observation_manifest_sha256="0" * 64),
    ):
        with pytest.raises(DataValidationError, match="mismatch"):
            supplement.publish_supplement(settings, config, replace(pins, **change))
    (settings.paths.reports / "model_monitor" / DAY).mkdir(parents=True)
    with pytest.raises(DataValidationError, match="failed observation"):
        supplement.publish_supplement(*recovered)
    assert not (settings.paths.reports / "historical_monitor_supplements").exists()


def test_backlog_not_admissible(recovered):
    settings, config, pins = recovered
    path = settings.paths.reports / "performance_observation" / DAY / "manifest.json"
    manifest = read(path)
    manifest["coverage"]["backlog_rows"] = 1
    atomic_write_json(path, manifest)
    with pytest.raises(DataValidationError, match="cutoff"):
        supplement.publish_supplement(
            settings, config, replace(pins, observation_manifest_sha256=file_sha256(path))
        )


def test_rehashed_child_and_changed_sources_fail(recovered):
    settings, config, _ = recovered
    out = supplement.publish_supplement(*recovered)
    manifest = read(out / "manifest.json")
    child = out / "health.json"
    atomic_write_json(child, {**read(child), "prediction_count": 7})
    manifest["artifact_hashes"][child.name] = file_sha256(child)
    atomic_write_json(out / "manifest.json", manifest)
    with pytest.raises(DataValidationError, match="reconstruction"):
        supplement.validate_supplement(settings, config, out, pin(out))
    (settings.paths.reports / DAY / "candidates.csv").write_text("changed")
    with pytest.raises(DataValidationError, match="INTEGRITY_CONFLICT"):
        supplement.validate_supplement(settings, config, out, pin(out))


def test_captured_projection_is_bound_to_prediction_keys_and_report(recovered):
    settings, config, _ = recovered
    out = supplement.publish_supplement(*recovered)
    manifest = read(out / "manifest.json")
    sample = out / supplement.SAMPLE
    original = pd.read_parquet(sample)
    for column, value, reason in (
        ("ts_code", "wrong", "prediction keys"),
        ("x", 0.123, "reconstruction"),
    ):
        changed = original.copy()
        changed.loc[0, column] = value
        changed.to_parquet(sample, index=False)
        manifest["artifact_hashes"][sample.name] = file_sha256(sample)
        atomic_write_json(out / "manifest.json", manifest)
        with pytest.raises(DataValidationError, match=reason):
            supplement.validate_supplement(settings, config, out, pin(out))


def test_previous_nav_cannot_stand_in_for_failed_day(recovered):
    settings, _, _ = recovered
    path = settings.paths.paper_trading / "alpha/equity_curve.parquet"
    curve = pd.read_parquet(path)
    curve.loc[curve.as_of != DAY].to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="historical NAV"):
        supplement.publish_supplement(*recovered)
