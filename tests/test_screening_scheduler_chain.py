"""Exercise scheduler, queue, worker, independent recovery and report readers together."""

import json
import sys
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from scripts.reports import render_daily_research_report as daily
from tests.screening_fixture import make_sources
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_api import NOW, fake_reply
from tests.test_screening_service import SOURCE, scenario

from ashare_quant import cli
from ashare_quant.config.settings import ScreeningPilot, ScreeningSettings, load_settings
from ashare_quant.orchestration.lock import configured_production_lock_path, production_lock
from ashare_quant.orchestration.production import ProductionPipelineResult
from ashare_quant.research.screening import dispatch, service, worker
from ashare_quant.research.screening.api import Client, screen_id
from ashare_quant.research.screening.evidence import build_evidence
from ashare_quant.research.screening.records import read_day
from ashare_quant.research.screening.transport import ScreenError


@pytest.mark.parametrize("recover", [False, True])
def test_scheduled_screen_through_daily_report(tmp_path, monkeypatch, capsys, recover):
    settings, pilot, fake, _ = scenario(tmp_path)
    settings.research.screening = ScreeningSettings(mode="manual", prompt_version="screen-v2")
    pilot_client = Client(settings, tmp_path, sender=fake.sender, now=lambda: NOW)
    probe = service.probe(settings, client=pilot_client)
    prior = service.execute(settings, *SOURCE, client=pilot_client)
    options = ScreeningSettings(
        mode="automatic",
        prompt_version="screen-v2",
        pilot=ScreeningPilot(as_of=pilot.as_of, run_id=pilot.run_id, screen_id=prior["screen_id"]),
    )
    settings.research.screening = options
    config = tmp_path / "test.yaml"
    paths = settings.paths
    config.write_text(
        yaml.safe_dump(
            {
                "paths": paths.model_dump(mode="json"),
                "research": {"screening": options.model_dump(mode="json")},
            }
        )
    )
    now = NOW + timedelta(days=1)
    day, run = "20240103", "automatic_run"
    manifest = paths.runs / day / run / "manifest.json"
    lock = configured_production_lock_path(paths.runs)
    sent = []

    def publish(as_of, **kwargs):
        assert as_of == day and not kwargs["dry_run"]
        with production_lock(lock):
            make_sources(tmp_path, 50, day, run)
        ref = SimpleNamespace(run_id=run, manifest_path=manifest)
        return ProductionPipelineResult(ref, "success", 0, day)

    def send(root, body, timeout):
        # Both the worker and any later manual recovery must release the writer lock.
        with production_lock(lock):
            name = body["text"]["format"]["name"]
            sent.append(name)
            if recover and sent == ["pool_review", "select_five"]:
                raise ScreenError("CREDENTIAL")
        batch = build_evidence(settings, day, run)
        return fake_reply(body, fake_first(batch) if name == "pool_review" else fake_second(batch))

    def launch(path, as_of, run_id, identity):
        try:
            return worker.run_job(load_settings(path), as_of, run_id, identity)
        except ScreenError as exc:
            return exc.code

    pipeline = Mock(side_effect=publish)
    launcher = Mock(side_effect=launch)
    monkeypatch.setattr(cli.ProductionPipeline, "run", pipeline)
    monkeypatch.setattr(
        cli, "ProductionScheduler", partial(cli.ProductionScheduler, now=lambda: now)
    )
    monkeypatch.setattr(dispatch, "dispatch", partial(dispatch.dispatch, now=now))
    monkeypatch.setattr(worker, "launch", launcher)
    monkeypatch.setattr(worker, "utc_now", lambda: now)
    monkeypatch.setattr(service, "utc_now", lambda: now)
    monkeypatch.setattr(
        service, "create_client", lambda s: Client(s, tmp_path, sender=send, now=lambda: now)
    )

    base = ["--config", str(config)]
    scheduled = [*base, "pipeline", "production"]
    assert cli.main(scheduled) == 0
    output = capsys.readouterr()
    expected = "CREDENTIAL" if recover else "READY"
    assert "pipeline_production: status=success" in output.out
    assert f"ai_screening status={expected}" in output.err
    batch = build_evidence(settings, day, run)
    sid = screen_id(options, batch)
    state = paths.runs / "ai_screening" / "queue" / day / f"{sid}.dispatch.json"
    assert json.loads(state.read_text())["status"] == expected
    assert read_day(settings, day, now)[0]["status"] == expected
    before = manifest.read_bytes(), state.read_bytes()
    source = ["--as-of", day, "--production-run-id", run]
    if recover:
        assert not (paths.reports / "ai_screening" / day / sid).exists()
        assert cli.main(scheduled) == 0
        assert "ALREADY_QUEUED" in capsys.readouterr().err
        assert cli.main([*base, "research-agent", "screen", "--manual", *source]) == 0
        assert "READY" in capsys.readouterr().out
    assert cli.main(scheduled) == 0
    output = capsys.readouterr()
    assert "already_successful" in output.out and "ALREADY_PUBLISHED" in output.err
    # Disable future launches without changing the protocol used by the report reader.
    values = yaml.safe_load(config.read_text())
    values["research"]["screening"]["mode"] = "disabled"
    config.write_text(yaml.safe_dump(values))
    assert cli.main(scheduled) == 0
    output = capsys.readouterr()
    assert "already_successful" in output.out and "ai_screening" not in output.err
    pipeline.assert_called_once()
    launcher.assert_called_once_with(config, day, run, sid)
    assert before == (manifest.read_bytes(), state.read_bytes())
    assert not paths.paper_trading.exists()
    row, evidence = read_day(settings, day, now)
    assert row["status"] == "READY" and evidence == batch and row["screen_id"] == sid
    page = tmp_path / "daily.html"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render",
            *base,
            *source,
            "--screen-id",
            sid,
            "--reports-root",
            str(paths.reports),
            "--output",
            str(page),
        ],
    )
    assert daily.main() == 0
    html = page.read_text()
    assert html.count("<article>") == 5 and "展示失败" not in html
    for rank, code in enumerate(row["selected"], 1):
        assert f"第 {rank} 名 · {code}" in html
    assert sent == ["pool_review", "select_five"] + (["select_five"] if recover else [])
    totals = pilot_client.budget.totals(now)
    assert totals["daily_micro_usd"] == row["micro_usd"] == prior["micro_usd"] > 0
    assert totals["monthly_micro_usd"] == probe.micro_usd + prior["micro_usd"] + row["micro_usd"]
    assert totals["monthly_reserved_micro_usd"] == 0
