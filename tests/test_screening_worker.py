import json
from datetime import timedelta
from unittest.mock import Mock

import pytest
import yaml
from tests.screening_fixture import make_sources
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_api import NOW, fake_reply
from tests.test_screening_service import SOURCE, scenario

from ashare_quant.cli import main
from ashare_quant.config.settings import ScreeningPilot, ScreeningSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration.scheduler import SchedulerResult
from ashare_quant.research.screening import dispatch, service, worker
from ashare_quant.research.screening.api import Client, screen_id
from ashare_quant.research.screening.evidence import build_evidence


def test_pilot_to_automatic_and_disable(tmp_path):
    settings, batch, client, calls = scenario(tmp_path, 10)
    service.probe(settings, client=client)
    report = service.execute(settings, *SOURCE, client=client)
    source = ("20240103", "next_run")
    make_sources(tmp_path, 10, *source)
    current = build_evidence(settings, *source)
    settings.research.screening = ScreeningSettings(mode="automatic")
    identity = screen_id(settings.research.screening, current)
    result = SchedulerResult("success", 0, "scheduler", tmp_path / "scheduler.json", *source)
    now = NOW + timedelta(days=1)

    def send(root, body, timeout):
        name = body["text"]["format"]["name"]
        calls.append(name)
        return fake_reply(
            body, fake_first(current) if name == "pool_review" else fake_second(current)
        )

    worker_client = Client(settings, tmp_path, sender=send, now=lambda: now)

    def start(config, day, run, job):
        return worker.run_job(settings, day, run, job, client=worker_client)

    def enqueue():
        return dispatch.dispatch(
            settings, tmp_path / "config.yaml", result, dry_run=False, now=now, launcher=start
        )

    assert enqueue() == "PILOT_REQUIRED"
    assert enqueue() == "ALREADY_QUEUED"
    assert len(calls) == 3
    settings.research.screening = ScreeningSettings(
        mode="automatic",
        pilot=ScreeningPilot(as_of=batch.as_of, run_id=batch.run_id, screen_id=report["screen_id"]),
    )
    path = settings.paths.runs / "ai_screening" / "queue" / source[0] / f"{identity}.json"
    original = path.read_text()
    payload = json.loads(original)
    payload["batch"]["source_hashes"]["decision.json"] = "0" * 64
    path.write_text(json.dumps(payload))
    with pytest.raises(DataValidationError):
        start(None, *source, identity)
    path.write_text(original)
    assert start(None, *source, identity) == "READY"
    assert enqueue() == "ALREADY_PUBLISHED"
    assert len(calls) == 5
    assert worker_client.budget.totals(now)["monthly_micro_usd"] == 5 * 23440
    settings.research.screening = ScreeningSettings()
    assert start(None, *source, identity) == "DISABLED"


def test_subprocess_drops_environment_and_reloads_mode(tmp_path, monkeypatch):
    config = tmp_path / "disabled.yaml"
    config.write_text("research: {screening: {mode: disabled}}")
    assert worker.launch(config, *SOURCE, "a" * 64) == "DISABLED"
    monkeypatch.setenv("OPENAI_API_KEY", "unexpected")
    monkeypatch.setenv("TUSHARE_TOKEN", "unexpected")
    run = Mock(return_value=Mock(returncode=1, stdout="untrusted"))
    monkeypatch.setattr(worker.subprocess, "run", run)
    assert worker.launch(config, *SOURCE, "a" * 64) == "WORKER_FAILED"
    assert "unexpected" not in str(run.call_args)


@pytest.mark.parametrize(
    "mode,dry", [("automatic", True), ("disabled", False), ("automatic", False)]
)
def test_cli_screen_failure_never_retries_production(tmp_path, mode, dry, monkeypatch, capsys):
    config = tmp_path / "settings.yaml"
    settings, _, _, _ = scenario(tmp_path, 5)
    config.write_text(
        yaml.safe_dump(
            {
                "paths": settings.paths.model_dump(mode="json"),
                "research": {"screening": {"mode": mode}},
            }
        )
    )
    scheduled = Mock(
        return_value=SchedulerResult("success", 0, "scheduler", tmp_path / "job", *SOURCE)
    )
    monkeypatch.setattr("ashare_quant.cli.ProductionScheduler.run", scheduled)
    broken = Mock(side_effect=OSError("untrusted"))
    monkeypatch.setattr(dispatch, "dispatch", broken)
    assert (
        main(
            [
                "--config",
                str(config),
                "pipeline",
                "production",
                "--as-of",
                SOURCE[0],
                *(["--dry-run"] if dry else []),
            ]
        )
        == 0
    )
    assert scheduled.call_count == 1
    output = capsys.readouterr()
    assert "status=success" in output.out
    assert "untrusted" not in output.err
    assert broken.call_count == int(mode == "automatic" and not dry)
