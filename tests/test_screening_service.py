import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_api import NOW, fake_reply
from tests.test_screening_evidence import fixture_settings

from ashare_quant.cli import main
from ashare_quant.config.settings import ScreeningSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration.lock import (
    ProductionLockError,
    configured_production_lock_path,
    production_lock,
)
from ashare_quant.research.screening import service
from ashare_quant.research.screening.api import Client, screen_id
from ashare_quant.research.screening.evidence import build_evidence
from ashare_quant.research.screening.transport import ScreenError

SOURCE = ("20240102", "fixture_run")


def scenario(root: Path, n: int = 50):
    settings = fixture_settings(root, n)
    settings.research.screening = ScreeningSettings(mode="manual")
    batch = build_evidence(settings, *SOURCE)
    calls = []

    def sender(project, body, timeout):
        # A production command must still be able to acquire its own lock here.
        with production_lock(configured_production_lock_path(settings.paths.runs), command="other"):
            name = body["text"]["format"]["name"]
            calls.append(name)
            if name == "screen_probe":
                data = {"choice": "beta", "checks": ["beta"]}
            else:
                data = fake_first(batch) if name == "pool_review" else fake_second(batch)
            return fake_reply(body, data)

    return settings, batch, Client(settings, root, sender=sender, now=lambda: NOW), calls


def _inputs(root):
    return {
        p.name: p.read_bytes() for p in (root / "reports" / "20240102").iterdir() if p.is_file()
    }


def test_offline_cli_chain(tmp_path, monkeypatch, capsys):
    settings, batch, client, calls = scenario(tmp_path)
    original = _inputs(tmp_path)
    config = tmp_path / "settings.yaml"
    config.write_text(yaml.safe_dump({"paths": settings.paths.model_dump(mode="json")}))
    base = ["--config", str(config), "research-agent"]
    source = ["--as-of", SOURCE[0], "--production-run-id", SOURCE[1]]
    identity = screen_id(client.options, batch)
    monkeypatch.setattr(service, "create_client", lambda _: client)
    monkeypatch.setattr(service, "utc_now", lambda: NOW)
    assert main([*base, "screen", *source, "--dry-run"]) == 0
    assert "PREVIEW" in capsys.readouterr().out
    assert not (tmp_path / "runs" / "ai_screening").exists()
    assert main([*base, "screen", *source, "--manual"]) == 2
    assert "PROBE_REQUIRED" in capsys.readouterr().err
    assert not calls
    for _ in range(2):
        assert main([*base, "screen-probe", "--manual"]) == 0
        assert main([*base, "screen", *source, "--manual"]) == 0
        for action in ("screen-status", "screen-validate"):
            assert main([*base, action, *source, "--screen-id", identity]) == 0
        assert "READY" in capsys.readouterr().out
    assert calls == ["screen_probe", "pool_review", "select_five"]
    assert original == _inputs(tmp_path)
    assert not settings.paths.paper_trading.exists()
    report = service.load_report(settings, *SOURCE, identity, now=NOW)
    assert len(report["picks"]) == 5 and len(report["reviews"]) == 50
    assert (
        service.load_report(
            settings, *SOURCE, identity, now=datetime(2024, 1, 3, 1, 30, tzinfo=UTC)
        )["status"]
        == "EXPIRED"
    )
    from scripts.reports import render_daily_research_report as renderer

    output = tmp_path / "example.html"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render",
            *source,
            "--screen-id",
            identity,
            "--config",
            str(config),
            "--reports-root",
            str(settings.paths.reports),
            "--output",
            str(output),
        ],
    )
    assert renderer.main() == 0
    html = output.read_text()
    assert 'id="gpt-screen"' in html and "000037.SZ" in html
    assert calls == ["screen_probe", "pool_review", "select_five"]


@pytest.mark.parametrize("n", [0, 4])
def test_insufficient_zero_requests(tmp_path, n):
    settings, batch, client, calls = scenario(tmp_path, n)
    report = service.execute(settings, *SOURCE, client=client)
    assert not calls and report["status"] == "INSUFFICIENT" and not report["picks"]


def test_restart_cannot_repeat_first(tmp_path, monkeypatch):
    settings, batch, client, calls = scenario(tmp_path)
    service.probe(settings, client=client)
    original = service.request_body

    def crash(*args):
        if len(args) == 3:
            raise SystemExit
        return original(*args)

    monkeypatch.setattr(service, "request_body", crash)
    with pytest.raises(SystemExit):
        service.execute(settings, *SOURCE, client=client)
    assert calls == ["screen_probe", "pool_review"]
    monkeypatch.setattr(service, "request_body", original)
    assert service.execute(settings, *SOURCE, client=client)["status"] == "READY"
    assert calls == ["screen_probe", "pool_review", "select_five"]


@pytest.mark.parametrize("failure", ["concurrent", "timeout", "replaced", "invalid", "stale"])
def test_job_safety(tmp_path, failure):
    settings, batch, client, calls = scenario(tmp_path)
    service.probe(settings, client=client)
    original = client.sender

    def send(project, body, timeout):
        if failure == "concurrent":
            with pytest.raises(ProductionLockError):
                service.execute(settings, *SOURCE, client=client)
        reply = original(project, body, timeout)
        if failure == "timeout":
            raise ScreenError("UNKNOWN")
        if failure == "invalid":
            reply.data["reviews"].pop()
        if failure == "replaced" and len(calls) == 3:
            path = settings.paths.reports / SOURCE[0] / "production_summary.json"
            payload = json.loads(path.read_text())
            path.write_text(json.dumps({**payload, "production_run_id": "other"}))
        return reply

    client.sender = send
    if failure == "concurrent":
        assert service.execute(settings, *SOURCE, client=client)["status"] == "READY"
        assert len(calls) == 3
        return
    if failure == "stale":
        client.now = lambda: datetime(2024, 1, 4, tzinfo=UTC)
    for _ in range(2):
        with pytest.raises((ScreenError, DataValidationError)):
            service.execute(settings, *SOURCE, client=client)
    assert len(calls) == {"stale": 1, "invalid": 2, "timeout": 2, "replaced": 3}[failure]
    assert not (settings.paths.reports / "ai_screening").exists()


def test_offline_api_key_boundary_and_mock_https(tmp_path, monkeypatch):
    import io
    from unittest.mock import Mock

    from tests.test_screening_transport import _response

    from ashare_quant.research.screening import transport

    settings, batch, _, _ = scenario(tmp_path)
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "pyproject.toml").touch()
    key = root / ".gpt_apikey"
    key.write_text("synthetic-auth-value\n")
    key.chmod(0o600)
    (tmp_path / ".gpt_apikey").write_text("wrong-root")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setattr(service, "PROJECT_ROOT", root)
    factory = Mock()
    monkeypatch.setattr(transport.http.client, "HTTPSConnection", factory)
    conn = factory.return_value
    calls = []

    def getresponse():
        _, kwargs = conn.request.call_args
        assert kwargs["headers"]["Authorization"] == "Bearer synthetic-auth-value"
        body = json.loads(kwargs["body"])
        assert not any(
            text in kwargs["body"]
            for text in (
                b".SZ",
                b"synthetic-auth-value",
                b"unrelated",
                b"wrong-root",
                b"fixture_run",
            )
        )
        name = body["text"]["format"]["name"]
        calls.append(name)
        data = {
            "screen_probe": {"choice": "beta", "checks": ["beta"]},
            "pool_review": fake_first(batch),
            "select_five": fake_second(batch),
        }[name]
        packet = _response()
        packet["id"] = "resp_" + name
        packet["max_output_tokens"] = body["max_output_tokens"]
        packet["output"][-1]["content"][0]["text"] = json.dumps(data)
        response = Mock(status=200)
        response.getheader.return_value = None
        response.read1.side_effect = io.BytesIO(json.dumps(packet).encode()).read1
        return response

    conn.getresponse.side_effect = getresponse
    client = service.create_client(settings)
    client.now = lambda: NOW
    service.probe(settings, client=client)
    assert service.execute(settings, *SOURCE, client=client)["status"] == "READY"
    key.rename(root / "removed")
    service.probe(settings, client=client)
    service.execute(settings, *SOURCE, client=client)
    assert calls == ["screen_probe", "pool_review", "select_five"]
    for directory in (settings.paths.reports, settings.paths.runs):
        for path in directory.rglob("*"):
            if path.is_file():
                assert b"synthetic-auth-value" not in path.read_bytes()


def test_failed_second_response_keeps_both_verified_charges(tmp_path):
    from ashare_quant.research.screening.records import read_day

    settings, _, client, _ = scenario(tmp_path)
    service.probe(settings, client=client)
    sender = client.sender

    def refuse(root, body, timeout):
        if body["text"]["format"]["name"] == "select_five":
            raise ScreenError("REFUSED", usage=fake_reply(body, {}))
        return sender(root, body, timeout)

    client.sender = refuse
    with pytest.raises(ScreenError, match="REFUSED"):
        service.execute(settings, *SOURCE, client=client)
    row, batch = read_day(settings, SOURCE[0], NOW)
    assert batch is None and row["status"] == "REFUSED" and row["micro_usd"] == 46880
