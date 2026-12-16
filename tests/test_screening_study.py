import json
from datetime import timedelta
from pathlib import Path

import pytest
import yaml
from tests.screening_fixture import make_sources
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_api import NOW, fake_reply
from tests.test_screening_service import SOURCE, scenario

from ashare_quant.config.settings import ScreeningPilot, ScreeningSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.research_policy import enforce_research_window, load_research_policy
from ashare_quant.research.screening import records, service, study
from ashare_quant.research.screening.api import Client
from ashare_quant.research.screening.evidence import build_evidence

DESIGN = study.Design(
    start="20240103",
    end="20240115",
    minimum_pairs=3,
    minimum_coverage=0.8,
    block_sessions=5,
    cost_stress_bps=20.0,
    max_drawdown=0.1,
)


def registered(tmp_path, allowed=False):
    settings, _, client, _ = scenario(tmp_path)
    service.probe(settings, client=client)
    pilot = service.execute(settings, *SOURCE, client=client)
    settings.research.screening = ScreeningSettings(
        mode="manual",
        pilot=ScreeningPilot(as_of=SOURCE[0], run_id=SOURCE[1], screen_id=pilot["screen_id"]),
    )
    policy = tmp_path / "policy.yaml"
    value = yaml.safe_load(Path("config/research_policy.yaml").read_text())
    if allowed:
        value["prospective_lockbox"]["allowed_consumers"].append("gpt_screening_evaluation")
    policy.write_text(yaml.safe_dump(value))
    plan = study.register(settings, DESIGN, policy, now=NOW)
    assert plan == study.register(settings, DESIGN, policy, now=NOW + timedelta(minutes=1))
    return settings, policy, plan["study_id"]


def day_two(tmp_path, settings):
    source = ("20240103", "next_run")
    make_sources(tmp_path, 50, *source)
    current = build_evidence(settings, *source)

    def send(root, body, timeout):
        data = (
            fake_first(current)
            if body["text"]["format"]["name"] == "pool_review"
            else fake_second(current)
        )
        return fake_reply(body, data)

    client = Client(settings, tmp_path, sender=send, now=lambda: NOW + timedelta(days=1))
    return service.execute(settings, *source, client=client)


def test_service_coverage_keeps_all_dates_and_rejects_unauthorized_outcomes(tmp_path):
    settings, policy, identity = registered(tmp_path)
    day_two(tmp_path, settings)
    records.record_failure(settings, "20240104", "REFUSED")
    later = NOW + timedelta(days=15)
    result = study.evaluate(settings, identity, DESIGN.end, policy, now=later)
    summary = result["summary"]
    assert summary["expected_days"] == 9
    assert summary["ready_days"] == 1 and summary["paired_days"] == 0
    assert result["days"][0]["label_state"] == "NOT_REQUESTED"
    assert result["days"][0]["exposure"]["selected"]["industry_max_share"] is None
    assert result["days"][1]["status"] == "REFUSED"
    assert summary["status_counts"]["MISSING"] == 7
    with pytest.raises(DataValidationError):
        study.evaluate(settings, identity, DESIGN.end, policy, attach=True, now=later)
    with pytest.raises(DataValidationError, match="backdate"):
        study.register(settings, DESIGN, policy, now=later)
    with pytest.raises(DataValidationError):
        study.evaluate(settings, identity, DESIGN.end, policy, now=NOW)


def test_approved_fixture_attaches_only_after_maturity(tmp_path, monkeypatch):
    from ashare_quant.research.screening import outcomes

    settings, policy, identity = registered(tmp_path, allowed=True)
    report = day_two(tmp_path, settings)
    added = report["batch"]["codes"][report["picks"][4]["candidate_id"]]
    calls = []

    def synthetic(settings, batch, observation_as_of, policy_path):
        assert observation_as_of == batch.exit_session == "20240111"
        calls.append(batch)
        return {
            code: {"value": 0.1 if code == added else 0.01, "reason": None}
            for code in batch.codes.values()
        }

    monkeypatch.setattr(outcomes, "load_outcomes", synthetic)
    later = NOW + timedelta(days=15)
    early = study.evaluate(settings, identity, "20240110", policy, now=later, attach=True)
    assert not calls and early["days"][0]["label_state"] == "NOT_MATURE"
    result = study.evaluate(settings, identity, "20240111", policy, now=later, attach=True)
    assert len(calls) == 1
    assert result["summary"]["paired_days"] == 1
    assert result["summary"]["paired_delta"] == pytest.approx(0.018)
    assert result["net_evaluation"] == "BLOCKED_NO_TOP5_ACCOUNTING"


def test_no_implicit_new_consumer_and_tamper_blocked(tmp_path):
    policy = load_research_policy(Path("config/research_policy.yaml"))
    with pytest.raises(DataValidationError, match="LOCKBOX"):
        enforce_research_window(
            policy,
            consumer="gpt_screening_evaluation",
            start_date=policy.prospective_lockbox.start_date,
            end_date=policy.prospective_lockbox.start_date,
        )
    settings, path, identity = registered(tmp_path)
    record = settings.paths.runs / "ai_screening" / "studies" / f"{identity}.json"
    payload = json.loads(record.read_text())
    payload["spec"]["sessions"].pop()
    record.write_text(json.dumps(payload))
    with pytest.raises(DataValidationError):
        study.evaluate(settings, identity, DESIGN.end, path, now=NOW + timedelta(days=15))


def test_registration_and_coverage_cli_cannot_read_unapproved_returns(
    tmp_path, monkeypatch, capsys
):
    from ashare_quant.cli import main

    settings, _, identity = registered(tmp_path)
    config = tmp_path / "study.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paths": settings.paths.model_dump(mode="json"),
                "research": {"screening": settings.research.screening.model_dump(mode="json")},
            }
        )
    )
    base = ["--config", str(config), "research-agent"]
    args = [
        value
        for key, item in DESIGN.model_dump().items()
        for value in ("--" + key.replace("_", "-"), str(item))
    ]
    monkeypatch.setattr(study, "utc_now", lambda: NOW)
    assert main([*base, "screen-register", *args]) == 0
    assert identity in capsys.readouterr().out
    monkeypatch.setattr(study, "utc_now", lambda: NOW + timedelta(days=15))
    evaluation = [*base, "screen-evaluate", "--study-id", identity, "--as-of", DESIGN.end]
    assert main(evaluation) == 0
    assert '"expected_days": 9' in capsys.readouterr().out
    assert main([*evaluation, "--attach-outcomes"]) == 2
    assert "RESEARCH_LOCKBOX_VIOLATION" in capsys.readouterr().err
