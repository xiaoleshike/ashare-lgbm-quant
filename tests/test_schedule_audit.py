"""Missed trigger, publication and component evidence are independent."""

import json
from datetime import UTC, datetime

import pandas as pd
import pytest
from tests.test_production_pipeline import make_pipeline
from tests.test_production_scheduler import calendar_store, make_scheduler, publish_completed_run
from tests.test_publication_protection import DAY, inventory

from ashare_quant.cli import main
from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.orchestration.lock import ProductionLockError, production_lock
from ashare_quant.orchestration.schedule_audit import audit_schedule
from ashare_quant.orchestration.scheduler import SchedulerInvocation

NOW = datetime(2024, 1, 8, 13, tzinfo=UTC)
FRIDAY = datetime(2024, 1, 5, 11, 31, tzinfo=UTC)


@pytest.fixture
def settings(tmp_path):
    paths = {
        k: tmp_path / v
        for k, v in dict(
            parquet_store="raw", runs="lock_root", reports="reports", paper_trading="paper_trading"
        ).items()
    }
    paths["runs"].mkdir()
    (paths["runs"] / ".production.lock").write_bytes(b"original")
    return AppSettings.model_validate({"paths": paths})


def day(settings, now=NOW):
    report = audit_schedule(settings, start_date=DAY, end_date=DAY, now=now)
    return report["days"][0]


def run(root, *, manual=False, soft_failure=False):
    pipeline, _ = make_pipeline(root)
    if soft_failure:
        pipeline.monitoring = object()
    else:
        from types import SimpleNamespace

        pipeline.governance_snapshot = SimpleNamespace(
            publish_daily=lambda *a, **kw: SimpleNamespace(
                snapshot_id="synthetic", artifact_paths=[], warnings=[]
            )
        )
    scheduler = make_scheduler(
        root, calendar_store(root, (DAY,)), pipeline, now=NOW if manual else FRIDAY
    )
    result = scheduler.run(
        DAY if manual else None, invocation_source="manual_cli" if manual else "systemd_timer"
    )
    assert result.status == "success"
    return result


def test_valid_timer_success_checked_against_original_run(tmp_path, settings):
    result = run(tmp_path)
    assert day(settings)["publication_status"] == "PUBLISHED_COMPLETE"
    assert day(settings)["issues"] == []
    data = json.loads(result.invocation_manifest.read_bytes())
    data["pipeline_run_id"] = "other"
    result.invocation_manifest.write_text(json.dumps(data))
    assert day(settings)["schedule_status"] == "UNVERIFIED_INVOCATION"


def test_manual_backfill_does_not_erase_missing_trigger_or_optional_failure(tmp_path, settings):
    result = run(tmp_path, manual=True, soft_failure=True)
    before = inventory(tmp_path)
    row = day(settings)
    assert row["schedule_status"] == "MISSING_INVOCATION"
    assert row["manual_invocations"][0]["trigger_day"] == "20240108"
    assert row["run_id"] == result.pipeline_run_id
    assert row["publication_status"] == "PUBLISHED_DEGRADED"
    assert row["components"]["monitoring"]["component_status"] == "failed"
    assert inventory(tmp_path) == before
    assert (settings.paths.runs / ".production.lock").read_bytes() == b"original"


def test_audit_detects_dated_content_replacement_despite_success(tmp_path, settings):
    run(tmp_path, soft_failure=True)
    file = tmp_path / "reports" / DAY / "ranking.csv"
    file.write_bytes(b"changed")
    row = day(settings)
    assert row["schedule_status"] == "SUCCESS"
    assert row["publication_status"] == "PUBLICATION_INTEGRITY_CONFLICT"
    assert [x["path"] for x in row["differences"]] == [DAY + "/ranking.csv"]


def test_calendar_and_due_boundary_are_independent_from_artifacts(tmp_path, settings):
    store = calendar_store(tmp_path, (DAY, "20240108"))
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame(
            [
                {"cal_date": "20240106", "exchange": "SSE", "is_open": 0},
                {"cal_date": "20240107", "exchange": "SZSE", "is_open": 0},
            ]
        ),
    )
    assert day(settings, now=FRIDAY)["schedule_status"] == "NOT_DUE"
    rows = audit_schedule(settings, start_date=DAY, end_date="20240108", now=NOW)["days"]
    assert [x["schedule_status"] for x in rows] == [
        "MISSING_INVOCATION",
        "NON_TRADING_DAY",
        "CALENDAR_UNVERIFIED",
        "MISSING_INVOCATION",
    ]
    assert rows[2]["full_update_status"] == "MISSING_INVOCATION"
    assert rows[0]["publication_status"] == "MISSING_PUBLICATION"
    publish_completed_run(tmp_path, DAY, "legacy", status="success")
    assert day(settings)["publication_status"] == "LEGACY_UNVERIFIED"


def invocation(root, trigger=FRIDAY, command="production"):
    return SchedulerInvocation(
        runs_root=root / "runs",
        source="systemd_timer",
        timezone="Asia/Shanghai",
        requested_as_of=None,
        trigger_time=trigger,
        service_execution_id="synthetic",
        command="ashare-quant pipeline " + command,
    )


def test_dry_run_skip_and_partial_output_are_not_completion(tmp_path, settings):
    calendar_store(tmp_path, (DAY,))
    invocation(tmp_path, command="production --dry-run").finish("success")
    assert day(settings)["schedule_status"] == "MISSING_INVOCATION"
    invocation(tmp_path).finish("skipped", skipped_reason="non_trading_day")
    folder = tmp_path / "reports" / DAY
    folder.mkdir(parents=True)
    (folder / "ranking.csv").touch()
    row = day(settings)
    assert row["schedule_status"] == "CALENDAR_DISAGREEMENT"
    assert row["publication_status"] == "PUBLICATION_INCOMPLETE"


def test_running_without_terminal_state_and_full_update_own_clock(tmp_path, settings):
    calendar_store(tmp_path, (DAY,))
    invocation(tmp_path)
    invocation(tmp_path, datetime(2024, 1, 7, 4, tzinfo=UTC), "full-update")
    assert day(settings, FRIDAY)["schedule_status"] == "RUNNING"
    rows = audit_schedule(settings, start_date=DAY, end_date="20240107", now=NOW)["days"]
    assert rows[0]["schedule_status"] == "STALE_RUNNING"
    assert rows[2]["full_update_status"] == "STALE_RUNNING"


def test_invalid_receipt_cannot_claim_success(tmp_path, settings):
    calendar_store(tmp_path, (DAY,))
    invocation(tmp_path).finish("success")
    assert day(settings)["schedule_status"] == "UNVERIFIED_INVOCATION"


def test_early_wakeup_cannot_satisfy_evening_timer(tmp_path, settings):
    calendar_store(tmp_path, (DAY,))
    invocation(tmp_path, FRIDAY.replace(hour=1)).finish("skipped", skipped_reason="non_trading_day")
    row = day(settings)
    assert row["schedule_status"] == "MISSING_INVOCATION"
    assert "CALENDAR_DISAGREEMENT" in row["issues"]
    assert not row["timer_invocations"][0]["scheduled_slot"]


def test_mixed_scheduler_snapshot_rejected(tmp_path, settings, monkeypatch):
    from ashare_quant.data.exceptions import DataValidationError
    from ashare_quant.orchestration import schedule_audit

    calendar_store(tmp_path, (DAY,))
    original = schedule_audit._inventory

    def read_and_trigger(*args):
        snapshot = original(*args)
        invocation(tmp_path)
        return snapshot

    monkeypatch.setattr(schedule_audit, "_inventory", read_and_trigger)
    with pytest.raises(DataValidationError, match="inventory changed"):
        day(settings)


def test_cli_no_writer_or_network_and_obeys_configured_lock(tmp_path, settings, capsys):
    calendar_store(tmp_path, (DAY,))
    config = tmp_path / "audit.json"
    config.write_text(json.dumps({"paths": settings.paths.model_dump(mode="json")}))
    args = [
        "--config",
        str(config),
        "pipeline",
        "audit-schedule",
        "--start-date",
        DAY,
        "--end-date",
        DAY,
    ]
    with production_lock(settings.paths.runs / ".production.lock"):
        with pytest.raises(ProductionLockError):
            day(settings)
        assert main(args) == 3
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["days"][0]["schedule_status"] == "MISSING_INVOCATION"
    assert not (tmp_path / "runs").exists()
    assert not settings.paths.reports.exists()
    (settings.paths.runs / ".production.lock").unlink()
    assert main(args) == 2
    assert not (settings.paths.runs / ".production.lock").exists()
