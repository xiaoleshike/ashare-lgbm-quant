"""Same-cutoff completion and the next scheduled observation reader."""

import json
from pathlib import Path

import pandas as pd
import pytest
from tests.test_scheduled_shadow_admission import monitor, owner, read, scheduled
from tests.test_shadow_observation_recovery import pin

from ashare_quant.cli import main
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.monitoring.performance.loader import load_observation_sources
from ashare_quant.monitoring.performance_observation.admission import aggregate_blocker
from ashare_quant.monitoring.performance_observation.hashing import frame_hash
from ashare_quant.monitoring.performance_observation.storage import observation_source_identity
from ashare_quant.monitoring.performance_observation.supplement import ROOT
from ashare_quant.orchestration.lock import production_lock
from ashare_quant.utils.manifest import atomic_write_json

DAY = "20240117"


def prepare(tmp_path: Path, monkeypatch):
    obs = scheduled(
        tmp_path,
        monkeypatch,
        extra_days=[
            ("20240104", "2024-01-04T11:30:00+00:00"),
            ("20240108", "2024-01-08T11:30:00+00:00"),
            ("20240109", "2024-01-10T01:30:00+00:00"),
        ],
        limit=1,
    )
    with owner(obs, DAY):
        first = obs.run(DAY)
    pins = obs.label_settings.production.shadow_observation_qualifications
    return obs, first, pins


def test_completion_keeps_parent_and_flows_into_next_session(tmp_path, monkeypatch):
    obs, first, pins = prepare(tmp_path, monkeypatch)
    digest = pin(first.output_dir)
    original = monitor(obs, DAY).manifest
    before = read(first.manifest_path)["coverage"]
    assert before["backlog_rows"] > 0
    options = dict(as_of=DAY, pins=pins, supplement_of=digest)
    with pytest.raises(DataValidationError, match="parent hash"):
        obs.recover(DAY, pins, supplement_of="1" * 64)
    plan = obs.recover(**options)
    assert plan["planned_rows"] == before["backlog_rows"]
    assert len(plan["signal_groups"]) >= 2
    assert not (obs.reports_root / ROOT).exists()
    with pytest.raises(DataValidationError, match="preview changed"):
        obs.recover(**options, apply_sha256="9" * 64)
    receipt = obs.recover(**options, apply_sha256=plan["preview_sha256"])
    assert receipt["coverage"]["backlog_rows"] == 0
    assert receipt["published"] and digest == pin(first.output_dir)
    assert monitor(obs, DAY).manifest == original
    with pytest.raises(DataValidationError, match="already exists"):
        obs.recover(**options, apply_sha256=plan["preview_sha256"])
    sources = load_observation_sources(
        obs.reports_root,
        DAY,
        settings=obs.label_settings,
        runs_root=obs.runs_root,
        include_supplement=True,
    )
    assert sources.backlog_rows == 0 and sources.restricted_dates
    assert len(sources.observations) == before["total_mature_rows"]
    assert f"{DAY}+supplement" in sources.source_hashes
    with owner(obs, "20240118"):
        later = obs.run("20240118")
        assert obs.run("20240118").idempotent
    batch = read(later.manifest_path)
    assert batch["coverage"]["previously_observed_rows"] == before["total_mature_rows"]
    assert batch["coverage"]["backlog_rows"] == 0
    assert f"{DAY}+supplement" in monitor(obs, "20240118").manifest["source_observation_hashes"]
    assert "OBSERVATION_ONLY" in aggregate_blocker(obs.reports_root, "20240118")
    path = obs.reports_root / ROOT / DAY / "manifest.json"
    item = read(path)
    item["shadow_selection"]["preview_sha256"] = "f" * 64
    item["source_identity_hash"] = observation_source_identity(item)
    atomic_write_json(path, item)
    with pytest.raises(DataValidationError, match="preview hash"):
        monitor(obs, "20240118")
    item["shadow_selection"]["preview_sha256"] = plan["preview_sha256"]
    item["shadow_selection"]["signal_groups"].reverse()
    item["source_identity_hash"] = observation_source_identity(item)
    atomic_write_json(path, item)
    with pytest.raises(DataValidationError, match="pinned backlog"):
        monitor(obs, "20240118")


def test_supplement_cli_owner_and_intervening_cutoff(tmp_path, monkeypatch, capsys):
    obs, first, pins = prepare(tmp_path, monkeypatch)
    cli = [
        "--config",
        str(obs.config_path),
        "monitor",
        "observation-recovery",
        "--as-of",
        DAY,
        "--qualification",
        pins[0],
        "--supplement-of",
        pin(first.output_dir),
    ]
    with production_lock(obs.runs_root / ".production.lock"):
        assert main(cli) == 3
    assert main(cli) == 0
    plan = json.loads(capsys.readouterr().out)
    with owner(obs, "20240118"):
        obs.run("20240118")
    assert main(cli + ["--apply-preview-sha256", plan["preview_sha256"]]) == 2
    assert not (obs.reports_root / ROOT).exists()


def test_streaming_hash_matches_original_cross_chunk():
    frame = pd.DataFrame(
        {
            "B": [1.0, 1.5, float("nan")] * 11000,
            "A": ["中", None, "X"] * 11000,
            "C": [True, False, False] * 11000,
        }
    )
    records = frame.astype(object).where(frame.notna(), None).to_dict("records")
    assert frame_hash(frame) == canonical_payload_hash(records)
    for record in records:
        if record["B"] == 1.0:
            record["B"] = 1
    assert frame_hash(frame, integral=True) == canonical_payload_hash(records)
    assert frame_hash(frame.iloc[:0]) == canonical_payload_hash([])


def test_ordinary_cli_and_production_stage_keep_requests_closed(tmp_path, monkeypatch, capsys):
    from dataclasses import replace

    from tests.test_production_pipeline import make_pipeline
    from tests.test_retraining_trigger import AS_OF, retraining_fixture

    from ashare_quant.retraining import ordinary
    from ashare_quant.retraining.service import RetrainingTriggerService
    from ashare_quant.retraining.sources import load_retraining_sources

    pipeline, _ = make_pipeline(tmp_path)
    obs, first, pins = prepare(tmp_path, monkeypatch)
    policy = Path("config/retraining_policy.yaml")
    pipeline.performance_observation = obs
    pipeline.retraining = RetrainingTriggerService(
        reports_root=obs.reports_root, config_path=obs.config_path, policy_path=policy
    )
    state = {"monitor_run_id": "fixture"}
    with pytest.raises(DataValidationError, match="backlog"):
        pipeline._retraining(DAY, state)
    kwargs = dict(as_of=DAY, pins=pins, supplement_of=pin(first.output_dir))
    obs.recover(**kwargs, apply_sha256=obs.recover(**kwargs)["preview_sha256"])
    # The health/alert validator is tested separately against its real publisher.
    fixture = retraining_fixture(tmp_path / "health")
    inputs = load_retraining_sources(fixture.reports_root, AS_OF)

    def verified(settings, day, hashes, metrics):
        assert all(not k.startswith(day + "+") for k in hashes)
        return replace(
            inputs,
            performance_metrics=metrics,
            alerts_manifest={**inputs.alerts_manifest, "alert_count": len(inputs.alerts["alerts"])},
        )

    monkeypatch.setattr(ordinary, "_verified_inputs", verified)
    cli = ["--config", str(obs.config_path), "retraining", "evaluate-ordinary", "--as-of", DAY]
    assert main(cli) == 2
    assert "zero backlog" in capsys.readouterr().err
    assert main(cli + ["--include-supplement"]) == 0
    assessment = json.loads(capsys.readouterr().out)
    assert assessment["excluded_rows"]["restricted"] == 6
    assert assessment["excluded_rows"]["late_or_unverified"] == 6
    assert assessment["requests_created"] == 0
    with owner(obs, "20240118"):
        pipeline._observe_performance("20240118", state)
        result = pipeline._retraining("20240118", state)
    assert result.status == "success"
    assert result.metrics["requests_created"] == 0
    assert result.metrics["mode"] == "ordinary_read_only"
    assert result.metrics["request_blocker"].startswith("SHADOW_OBSERVATION_ONLY")
    assert all(d["status"] == "INSUFFICIENT_OBSERVATIONS" for d in result.metrics["decisions"])
    assert not result.artifact_paths
    assert not list(obs.reports_root.rglob("training_request.json"))
