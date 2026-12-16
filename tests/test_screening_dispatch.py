"""Post-production scheduling against an isolated synthetic release."""

import json
from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock

import pandas as pd
import pytest
from tests.test_screening_api import NOW
from tests.test_screening_service import SOURCE, scenario

from ashare_quant.config.settings import ScreeningSettings
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.orchestration.lock import configured_production_lock_path, production_lock
from ashare_quant.orchestration.scheduler import ProductionScheduler, SchedulerResult
from ashare_quant.research.screening import service
from ashare_quant.research.screening.api import screen_id
from ashare_quant.research.screening.dispatch import dispatch


def _fixture(root, *, probe=True, n=5):
    settings, batch, client, calls = scenario(root, n)
    settings.research.screening = ScreeningSettings(mode="automatic")
    if probe:
        service.probe(settings, client=client)
        assert calls == ["screen_probe"]
    result = SchedulerResult("success", 0, "test", root / "invocation.json", *SOURCE)
    key = screen_id(settings.research.screening, batch)
    queue = settings.paths.runs / "ai_screening" / "queue" / SOURCE[0] / f"{key}.json"
    return settings, batch, client, result, queue


def _call(settings, result, launcher, **kwargs):
    return dispatch(
        settings,
        settings.paths.runs.parent / "config.yaml",
        result,
        launcher=launcher,
        dry_run=kwargs.pop("dry_run", False),
        now=kwargs.pop("now", NOW),
        **kwargs,
    )


def test_scheduled_skip_uses_the_only_valid_today_release(tmp_path):
    settings, batch, client, _, queue = _fixture(tmp_path)
    pipeline = Mock()
    scheduler = ProductionScheduler(
        settings=settings,
        raw_store=ParquetDataStore(settings.paths.parquet_store),
        pipeline=pipeline,
        reports_root=settings.paths.reports,
        runs_root=settings.paths.runs,
        now=lambda: NOW,
    )
    result = scheduler.run(None)
    assert result.skipped_reason == "already_successful" and result.pipeline_run_id is None
    before = result.invocation_manifest.read_bytes()
    invoked = []

    def start(config, day, run, identity):
        with production_lock(configured_production_lock_path(settings.paths.runs)):
            invoked.append((config, day, run, identity))
            assert json.loads(queue.read_text()) == {
                "as_of": day,
                "run_id": run,
                "screen_id": identity,
                "batch": batch.model_dump(mode="json"),
            }
        # Another scheduler may arrive while the first worker is still alive.
        assert _call(settings, result, start) == "ALREADY_QUEUED"
        return "WORKER_FAILED"

    assert _call(settings, result, start) == "WORKER_FAILED"
    assert _call(settings, result, start) == "ALREADY_QUEUED"
    assert invoked == [(tmp_path / "config.yaml", *SOURCE, queue.stem)]
    assert json.loads(queue.with_suffix(".dispatch.json").read_text())["status"] == "WORKER_FAILED"
    assert result.invocation_manifest.read_bytes() == before
    pipeline.run.assert_not_called()
    assert not settings.paths.paper_trading.exists()


def test_success_and_independent_failure_do_not_rerun(tmp_path):
    settings, _, _, result, queue = _fixture(tmp_path)
    launcher = Mock(side_effect=RuntimeError("private exception details"))
    assert _call(settings, result, launcher) == "LAUNCH_FAILED"
    assert _call(settings, result, launcher) == "ALREADY_QUEUED"
    launcher.assert_called_once()
    assert result.status == "success" and result.exit_code == 0
    assert "private exception" not in queue.with_suffix(".dispatch.json").read_text()
    queue.write_text("{}")
    assert _call(settings, result, launcher) == "INVALID_QUEUE"
    launcher.assert_called_once()


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"status": "failed", "exit_code": 2}, "SKIPPED"),
        ({"status": "skipped", "skipped_reason": "non_trading_day"}, "SKIPPED"),
        ({"resolved_as_of": "20240101"}, "NOT_TODAY"),
        ({"pipeline_run_id": None}, "SOURCE_INVALID"),
        ({"pipeline_run_id": "different"}, "SOURCE_INVALID"),
    ],
)
def test_only_successful_explicit_run_or_valid_skip(tmp_path, change, expected):
    settings, _, _, result, queue = _fixture(tmp_path)
    launcher = Mock()
    assert _call(settings, replace(result, **change), launcher) == expected
    launcher.assert_not_called()
    assert not queue.exists()


def test_market_readiness_mode_probe_and_busy_lock_gates(tmp_path):
    settings, _, _, result, queue = _fixture(tmp_path, probe=False)
    launcher = Mock()
    assert _call(settings, result, launcher, dry_run=True) == "DRY_RUN"
    assert _call(settings, result, launcher, now=NOW - timedelta(minutes=31)) == "NOT_READY"
    assert _call(settings, result, launcher, now=NOW.replace(tzinfo=None)) == "NOT_TODAY"
    assert _call(settings, result, launcher) == "PROBE_REQUIRED"
    with production_lock(configured_production_lock_path(settings.paths.runs)):
        assert _call(settings, result, launcher) == "LOCKED"
    for mode in ("disabled", "manual"):
        settings.research.screening = ScreeningSettings(mode=mode)
        assert _call(settings, result, launcher) == "DISABLED"
    assert not queue.parent.exists()
    launcher.assert_not_called()


@pytest.mark.parametrize("missing", ["today", "tail"])
def test_sse_calendar_is_mandatory_even_if_another_exchange_opens(tmp_path, missing):
    settings, _, _, result, queue = _fixture(tmp_path)
    path = settings.paths.parquet_store / "trade_cal/year=2024/month=01/data.parquet"
    calendar = pd.read_parquet(path)
    calendar.loc[0 if missing == "today" else 4, "exchange"] = "SZSE"
    calendar.to_parquet(path, index=False)
    launcher = Mock()
    assert _call(settings, result, launcher) == "CALENDAR_INCOMPLETE"
    launcher.assert_not_called()
    assert not queue.exists()


def test_already_published_replays_consumer_and_rejects_damage(tmp_path):
    settings, _, client, result, queue = _fixture(tmp_path, n=4)
    local = service.execute(settings, *SOURCE, client=client)
    assert local["status"] == "INSUFFICIENT"
    launcher = Mock()
    assert _call(settings, result, launcher) == "ALREADY_PUBLISHED"
    report = settings.paths.reports / "ai_screening" / SOURCE[0] / queue.stem / "top5.md"
    report.write_text("tampered")
    assert _call(settings, result, launcher) == "INVALID"
    launcher.assert_not_called()
    assert not queue.exists()


def test_no_launch_when_redirected_or_an_attempt_already_exists(tmp_path):
    settings, _, _, result, queue = _fixture(tmp_path)
    launcher = Mock()
    work = settings.paths.runs / "ai_screening" / SOURCE[0] / queue.stem
    work.mkdir(parents=True)
    assert _call(settings, result, launcher) == "REVIEW_REQUIRED"
    queue.parent.parent.symlink_to(tmp_path)
    assert _call(settings, result, launcher) == "INVALID"
    launcher.assert_not_called()
    assert not queue.exists()
