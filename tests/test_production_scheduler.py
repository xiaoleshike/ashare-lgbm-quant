from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from tests.test_production_pipeline import make_pipeline

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import ALL_DATASETS, get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.orchestration import scheduler as scheduler_module
from ashare_quant.orchestration.lock import (
    ProductionLockError,
    production_lock,
    release_production_lock,
)
from ashare_quant.orchestration.production import ProductionPipelineResult
from ashare_quant.orchestration.publication import REQUIRED_REPORT_ARTIFACTS
from ashare_quant.orchestration.run_manifest import (
    create_run,
    record_failure,
    update_run_status,
)
from ashare_quant.orchestration.scheduler import (
    FullDataUpdateScheduler,
    ProductionScheduler,
    latest_completed_trading_date,
    resolve_automatic_production_date,
)
from ashare_quant.utils.manifest import atomic_write_json


def test_automatic_date_resolves_today_after_ready_time(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    settings = AppSettings()

    decision = resolve_automatic_production_date(
        store,
        settings,
        now=datetime(2026, 7, 24, 11, 0, tzinfo=UTC),  # 19:00 Asia/Shanghai
    )

    assert decision.status == "run"
    assert decision.resolved_as_of == "20260724"


def test_automatic_date_does_not_run_before_market_data_ready(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724",))

    decision = resolve_automatic_production_date(
        store,
        AppSettings(),
        now=datetime(2026, 7, 24, 10, 29, tzinfo=UTC),  # 18:29 Asia/Shanghai
    )

    assert decision.status == "skipped"
    assert decision.resolved_as_of == "20260724"
    assert decision.reason == "market_data_not_ready"


def test_non_trading_day_skips_without_falling_back(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame([{"exchange": "SSE", "cal_date": "20260725", "is_open": 0}]),
    )
    pipeline = FakePipeline(tmp_path)
    scheduler = make_scheduler(
        tmp_path,
        store,
        pipeline,
        now=datetime(2026, 7, 25, 12, 0, tzinfo=UTC),
    )

    result = scheduler.run(None)

    assert result.status == "skipped"
    assert result.resolved_as_of is None
    assert result.skipped_reason == "non_trading_day"
    assert pipeline.calls == []
    invocation = read_json(result.invocation_manifest)
    assert invocation["skipped"] is True
    assert invocation["pipeline_run_id"] is None


def test_unknown_calendar_day_cannot_look_like_a_legal_skip(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724", "20260727"))
    pipeline = FakePipeline(tmp_path)
    result = make_scheduler(
        tmp_path, store, pipeline, now=datetime(2026, 7, 25, 12, tzinfo=UTC)
    ).run(None)
    assert result.status == "failed" and result.exit_code != 0 and not pipeline.calls
    assert "CALENDAR_UNVERIFIED" in str(read_json(result.invocation_manifest)["error_message"])


def test_other_exchange_is_not_sse_calendar_evidence(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame([{"exchange": "SZSE", "cal_date": "20260727", "is_open": 1}]),
    )
    pipeline = FakePipeline(tmp_path)
    result = make_scheduler(
        tmp_path, store, pipeline, now=datetime(2026, 7, 27, 12, tzinfo=UTC)
    ).run(None)
    assert result.status == "failed" and not pipeline.calls


def test_full_update_does_not_silently_roll_past_a_calendar_hole(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260723", "20260727"))
    with pytest.raises(DataValidationError, match="CALENDAR_UNVERIFIED"):
        latest_completed_trading_date(
            store, "Asia/Shanghai", now=datetime(2026, 7, 25, 1, tzinfo=UTC)
        )


@pytest.mark.parametrize("flags", [[], [None], [2], [1, 1], [1, 0]])
def test_unknown_or_duplicate_calendar_fails_before_pipeline(tmp_path, monkeypatch, flags):
    store = ParquetDataStore(tmp_path / "raw")
    calendar = pd.DataFrame(
        {"exchange": ["SSE"] * len(flags), "cal_date": ["20260724"] * len(flags), "is_open": flags}
    )
    monkeypatch.setattr(store, "read_dataset", lambda *a, **kw: calendar)
    pipeline = FakePipeline(tmp_path)
    scheduler = make_scheduler(tmp_path, store, pipeline, now=datetime(2026, 7, 24, 12, tzinfo=UTC))
    result = scheduler.run(None)
    assert result.exit_code == 2 and "CALENDAR_UNVERIFIED" in result.error_message
    assert not pipeline.calls


def test_full_update_crosses_explicit_closures_only_until_local_close(tmp_path):
    store = calendar_store(tmp_path, ("20251231", "20260105"))
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame(
            [
                {"exchange": "SSE", "cal_date": date, "is_open": 0}
                for date in ("20260101", "20260102", "20260103", "20260104")
            ]
        ),
    )
    close = datetime(2026, 1, 5, 7, tzinfo=UTC)
    assert (
        latest_completed_trading_date(store, "Asia/Shanghai", now=close.replace(hour=6, minute=59))
        == "20251231"
    )
    assert latest_completed_trading_date(store, "Asia/Shanghai", now=close) == "20260105"


def test_retry_cannot_overwrite_evidence_from_first_attempt(tmp_path):
    store = calendar_store(tmp_path, ("20260724",))
    pipeline = FakePipeline(tmp_path, fail=True)
    scheduler = make_scheduler(tmp_path, store, pipeline, now=datetime(2026, 7, 24, 12, tzinfo=UTC))
    scheduler.settings.production.scheduler.max_pipeline_attempts = 2

    def partial(_):
        folder = tmp_path / "reports" / "20260724"
        folder.mkdir(parents=True)
        (folder / "summary.json").touch()

    scheduler._sleeper = partial
    result = scheduler.run(None)
    assert result.status == "failed" and "PUBLICATION_INCOMPLETE" in result.error_message
    assert pipeline.calls == [("20260724", False)]
    assert len(read_json(result.invocation_manifest)["attempts"]) == 2


def test_explicit_as_of_preserves_requested_date_without_auto_replacement(
    tmp_path: Path,
) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    pipeline = FakePipeline(tmp_path)
    scheduler = make_scheduler(
        tmp_path,
        store,
        pipeline,
        now=datetime(2026, 7, 25, 1, 0, tzinfo=UTC),
    )

    result = scheduler.run("20260724", dry_run=True)

    assert result.status == "success"
    assert result.resolved_as_of == "20260724"
    assert pipeline.calls == [("20260724", True)]


def test_existing_valid_publication_is_skipped(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    publish_completed_run(tmp_path, "20260724", "existing-run", status="success")
    pipeline = FakePipeline(tmp_path)
    scheduler = make_scheduler(
        tmp_path,
        store,
        pipeline,
        now=datetime(2026, 7, 24, 12, 0, tzinfo=UTC),
    )

    result = scheduler.run(None)

    assert result.status == "skipped"
    assert result.skipped_reason == "already_successful"
    assert pipeline.calls == []


def test_failed_summary_is_neither_success_nor_permission_to_overwrite(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    publish_completed_run(tmp_path, "20260724", "failed-run", status="failed")
    pipeline = FakePipeline(tmp_path)
    scheduler = make_scheduler(
        tmp_path,
        store,
        pipeline,
        now=datetime(2026, 7, 24, 12, 0, tzinfo=UTC),
    )

    result = scheduler.run(None)

    assert result.status == "failed"
    assert "not successful" in (result.error_message or "")
    assert pipeline.calls == []
    assert (
        read_json(tmp_path / "reports/20260724/production_summary.json")["run_id"] == "failed-run"
    )


def test_scheduler_manifest_records_systemd_context(tmp_path: Path, monkeypatch) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    pipeline = FakePipeline(tmp_path)
    scheduler = make_scheduler(
        tmp_path,
        store,
        pipeline,
        now=datetime(2026, 7, 24, 12, 0, tzinfo=UTC),
    )
    monkeypatch.setenv("INVOCATION_ID", "systemd-execution-id")

    result = scheduler.run(None, invocation_source="systemd_timer")
    invocation = read_json(result.invocation_manifest)
    run_manifest = read_json(pipeline.last_run.manifest_path)

    assert invocation["invocation_source"] == "systemd_timer"
    assert invocation["resolved_as_of"] == "20260724"
    assert invocation["service_execution_id"] == "systemd-execution-id"
    assert invocation["pipeline_run_id"] == pipeline.last_run.run_id
    assert run_manifest["invocation_source"] == "systemd_timer"
    assert run_manifest["scheduler_invocation_id"] == invocation["invocation_id"]
    assert run_manifest["resolved_as_of"] == "20260724"
    assert run_manifest["timezone"] == "Asia/Shanghai"


@pytest.fixture
def locked_timer(tmp_path, monkeypatch):
    pipeline, calls = make_pipeline(tmp_path, include_paper_trading=True)
    monkeypatch.setenv("INVOCATION_ID", "production-service")
    monkeypatch.setenv("ASHARE_QUANT_INVOCATION_SOURCE", "systemd_timer")
    scheduler = ProductionScheduler(
        settings=AppSettings(),
        raw_store=calendar_store(tmp_path, ("20240105",)),
        pipeline=pipeline,
        reports_root=tmp_path / "reports",
        runs_root=tmp_path / "runs",
        now=lambda: datetime.fromisoformat("2024-01-05T19:30:23+08:00"),
        sleeper=lambda _: pytest.fail("unexpected wait"),
    )
    with production_lock(pipeline.lock_path, command="ashare-quant data update") as holder:
        yield scheduler, holder, calls


def test_timer_waits_before_run_then_publishes_and_runs_paper_once(locked_timer):
    scheduler, holder, calls = locked_timer
    sleeps = []

    def release_after_two_polls(seconds):
        assert not calls and not list(scheduler.runs_root.glob("[0-9]*/*/manifest.json"))
        sleeps.append(seconds)
        if len(sleeps) == 2:
            release_production_lock(holder)

    scheduler._sleeper = release_after_two_polls
    result = scheduler.run(None)
    assert result.status == "success", result
    assert sleeps == [30, 30]
    assert calls.count("model_predict") == calls.count("paper_trading_daily") == 1
    receipt = read_json(result.invocation_manifest)
    assert receipt["lock_wait"]["retries"] == 2
    assert "data update" in receipt["lock_wait"]["last_error"]
    assert len(receipt["attempts"]) == 1
    assert receipt["service_execution_id"] == "production-service"
    assert receipt["scheduler_trigger_time"] == "2024-01-05T19:30:23+08:00"
    assert len(list(scheduler.runs_root.glob("[0-9]*/*/manifest.json"))) == 1


def test_timer_exhausted_lock_wait_preserves_owner_and_never_starts(locked_timer):
    scheduler, holder, calls = locked_timer
    owner = holder.path.read_bytes()
    sleeps = []
    scheduler._sleeper = sleeps.append
    result = scheduler.run(None)
    assert result.exit_code == 3 and result.pipeline_run_id is None
    assert sleeps == [30] * 120
    assert not calls and holder.path.read_bytes() == owner
    receipt = read_json(result.invocation_manifest)
    assert receipt["status"] == "failed" and receipt["lock_wait"]["retries"] == 120
    assert "data update" in receipt["error_message"]


def test_timer_lock_wait_does_not_start_after_oversleep(locked_timer, monkeypatch):
    scheduler, holder, calls = locked_timer
    clock = 0
    monkeypatch.setattr(scheduler_module, "time_module", SimpleNamespace(monotonic=lambda: clock))

    def oversleep(seconds):
        nonlocal clock
        assert seconds == 30
        clock += 3601
        release_production_lock(holder)

    scheduler._sleeper = oversleep
    result = scheduler.run(None)
    assert result.exit_code == 3 and result.pipeline_run_id is None
    assert "deadline" in result.error_message and not calls
    assert read_json(result.invocation_manifest)["lock_wait"]["retries"] == 1


@pytest.mark.parametrize("change", ["midnight", "calendar", "complete", "partial"])
def test_timer_rechecks_session_and_publication_after_lock_wait(tmp_path, locked_timer, change):
    scheduler, holder, calls = locked_timer

    def change_while_waiting(_):
        release_production_lock(holder)
        if change == "midnight":
            scheduler._now = lambda: datetime.fromisoformat("2024-01-06T00:00:01+08:00")
        elif change == "calendar":
            scheduler.raw_store.write(
                get_dataset_spec("trade_cal"),
                pd.DataFrame([{"exchange": "SSE", "cal_date": "20240105", "is_open": 0}]),
            )
        elif change == "complete":
            publish_completed_run(tmp_path, "20240105", "other", status="success")
        else:
            folder = scheduler.reports_root / "20240105"
            folder.mkdir(parents=True)
            (folder / "summary.json").touch()

    scheduler._sleeper = change_while_waiting
    result = scheduler.run(None)
    assert not calls and holder.released and result.resolved_as_of == "20240105"
    if change == "complete":
        assert result.status == "skipped" and result.skipped_reason == "already_successful"
    else:
        assert result.status == "failed" and result.exit_code != 0
        if change == "partial":
            assert "PUBLICATION_INCOMPLETE" in result.error_message


@pytest.mark.parametrize("case", ["manual", "explicit", "dry", "no_service_id", "early"])
def test_lock_wait_only_for_scheduled_production(locked_timer, monkeypatch, case):
    scheduler, holder, calls = locked_timer
    if case == "no_service_id":
        monkeypatch.delenv("INVOCATION_ID")
    if case == "early":
        scheduler._now = lambda: datetime.fromisoformat("2024-01-05T19:00:00+08:00")
    result = scheduler.run(
        "20240105" if case == "explicit" else None,
        dry_run=case == "dry",
        invocation_source="manual_cli" if case == "manual" else None,
    )
    assert result.exit_code == 3 and not calls and not holder.released
    assert "lock_wait" not in read_json(result.invocation_manifest)


def test_unclassified_lock_error_never_restarts_production(locked_timer, monkeypatch):
    scheduler, holder, calls = locked_timer
    release_production_lock(holder)

    def fail(*args, **kwargs):
        calls.append("started")
        raise ProductionLockError("not an admission failure")

    monkeypatch.setattr(scheduler.pipeline, "run", fail)
    result = scheduler.run(None)
    assert result.exit_code == 3 and calls == ["started"]


def test_failed_pipeline_returns_nonzero_and_preserves_failure_manifest(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    pipeline = FakePipeline(tmp_path, fail=True)
    scheduler = make_scheduler(
        tmp_path,
        store,
        pipeline,
        now=datetime(2026, 7, 24, 12, 0, tzinfo=UTC),
    )

    result = scheduler.run("20260724")

    assert result.status == "failed"
    assert result.exit_code != 0
    assert read_json(result.invocation_manifest)["status"] == "failed"
    assert not (tmp_path / "reports" / "20260724" / "production_summary.json").exists()


def test_transient_pipeline_failure_has_bounded_audited_retries(tmp_path: Path) -> None:
    store = calendar_store(tmp_path, ("20260724",))
    pipeline = FakePipeline(tmp_path, fail=True)
    settings = AppSettings.model_validate(
        {
            "production": {
                "scheduler": {
                    "max_pipeline_attempts": 2,
                    "retry_backoff_seconds": 0,
                }
            }
        }
    )
    scheduler = ProductionScheduler(
        settings=settings,
        raw_store=store,
        pipeline=pipeline,
        reports_root=tmp_path / "reports",
        runs_root=tmp_path / "runs",
        now=lambda: datetime(2026, 7, 24, 12, 0, tzinfo=UTC),
        sleeper=lambda _: None,
    )

    result = scheduler.run("20260724")
    invocation = read_json(result.invocation_manifest)

    assert result.status == "failed"
    assert len(pipeline.calls) == 2
    assert len(invocation["attempts"]) == 2
    run_ids = [attempt["pipeline_run_id"] for attempt in invocation["attempts"]]
    assert len(set(run_ids)) == 2


def test_weekly_full_update_resolves_trade_cal_and_uses_all_update_controls(
    tmp_path: Path, monkeypatch
) -> None:
    store = calendar_store(tmp_path, ("20260727", "20260728", "20260729"))
    calls: list[tuple[tuple[str, ...], str, bool, bool]] = []

    class FakeIngestion:
        def __init__(self, settings, raw_store) -> None:
            pass

        def update(
            self,
            datasets: tuple[str, ...],
            end_date: str,
            refresh_snapshots: bool,
            repair_gaps: bool,
        ) -> list[object]:
            calls.append((datasets, end_date, refresh_snapshots, repair_gaps))
            return []

    class FakeValidator:
        def __init__(self, raw_store, *, mapping_path: Path, cutoff: str) -> None:
            pass

        def validate_all(self, datasets: tuple[str, ...], *, downloads) -> list[object]:
            assert datasets == ALL_DATASETS
            assert downloads == []
            return []

    monkeypatch.setattr(
        "ashare_quant.orchestration.scheduler.DataIngestionService",
        FakeIngestion,
    )
    monkeypatch.setattr(
        "ashare_quant.orchestration.scheduler.DataValidator",
        FakeValidator,
    )
    config = tmp_path / "config.yaml"
    config.write_text("project_name: scheduler-test\n", encoding="utf-8")
    updater = FullDataUpdateScheduler(
        settings=AppSettings(),
        config_path=config,
        raw_store=store,
        runs_root=tmp_path / "runs",
        lock_path=tmp_path / "runs" / ".production.lock",
        now=lambda: datetime(2026, 7, 29, 4, 0, tzinfo=UTC),  # Wednesday noon CST
    )

    result = updater.run(invocation_source="systemd_timer")

    assert result.status == "success"
    assert result.resolved_as_of == "20260728"
    assert calls == [(ALL_DATASETS, "20260728", True, True)]


def test_systemd_units_do_not_construct_dates_or_invoke_forbidden_workflows() -> None:
    production_service = Path("deploy/systemd/ashare-quant-production.service").read_text(
        encoding="utf-8"
    )
    production_timer = Path("deploy/systemd/ashare-quant-production.timer").read_text(
        encoding="utf-8"
    )
    full_update_service = Path("deploy/systemd/ashare-quant-full-update.service").read_text(
        encoding="utf-8"
    )
    full_update_timer = Path("deploy/systemd/ashare-quant-full-update.timer").read_text(
        encoding="utf-8"
    )
    combined = production_service + full_update_service

    assert "Type=oneshot" in production_service
    assert "User=@RUN_USER@" in production_service
    assert "pipeline production" in production_service
    assert "pipeline full-update" in full_update_service
    assert "--as-of" not in production_service
    assert "$(date" not in combined
    assert " date " not in combined
    assert "train" not in combined.lower()
    assert "promote" not in combined.lower()
    assert "paper" not in combined.lower()
    assert "order" not in combined.lower()
    assert "Mon..Fri *-*-* 19:30:00 Asia/Shanghai" in production_timer
    assert "Wed,Sun *-*-* 12:00:00 Asia/Shanghai" in full_update_timer


def test_scheduler_source_has_no_training_promotion_or_trading_calls() -> None:
    source = Path("src/ashare_quant/orchestration/scheduler.py").read_text(encoding="utf-8")

    assert ".train(" not in source
    assert ".promote_model(" not in source
    assert "paper_trading" not in source
    assert "create_order" not in source


def test_environment_example_contains_no_secret() -> None:
    content = Path("deploy/systemd/ashare-quant.env.example").read_text(encoding="utf-8")

    assert content == "TUSHARE_TOKEN=REPLACE_ME\nPYTHONUNBUFFERED=1\n"


def test_install_dry_run_does_not_touch_systemd(tmp_path: Path) -> None:
    env_file = tmp_path / "ashare-quant.env"
    env_file.write_text("TUSHARE_TOKEN=test-placeholder\n", encoding="utf-8")
    before = {
        path: path.stat().st_mtime_ns for path in Path("/etc/systemd/system").glob("ashare-quant-*")
    }

    result = subprocess.run(  # noqa: S603 - fixed repository script with test-owned arguments.
        [
            str(Path.cwd() / "scripts/install_production_timer.sh"),
            "--project-dir",
            str(Path.cwd()),
            "--user",
            os.environ.get("USER", str(os.getuid())),
            "--venv",
            str(Path.cwd() / ".venv"),
            "--env-file",
            str(env_file),
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    after = {
        path: path.stat().st_mtime_ns for path in Path("/etc/systemd/system").glob("ashare-quant-*")
    }

    assert result.returncode == 0, result.stderr
    assert "Dry run: no files or systemd state will be modified." in result.stdout
    assert before == after


class FakePipeline:
    def __init__(self, root: Path, *, fail: bool = False) -> None:
        self.root = root
        self.fail = fail
        self.calls: list[tuple[str, bool]] = []
        self.last_run = None

    def run(
        self,
        as_of: str,
        *,
        dry_run: bool = False,
        invocation_source: str = "manual_cli",
        scheduler_trigger_time: str | None = None,
        scheduler_invocation_id: str | None = None,
        service_execution_id: str | None = None,
        timezone: str | None = None,
    ) -> ProductionPipelineResult:
        self.calls.append((as_of, dry_run))
        run = create_run(
            "pipeline production",
            runs_root=self.root / "runs",
            pipeline_type="production_daily",
            as_of=as_of,
            invocation_source=invocation_source,
            resolved_as_of=as_of,
            timezone=timezone,
            scheduler_trigger_time=scheduler_trigger_time,
            scheduler_invocation_id=scheduler_invocation_id,
            service_execution_id=service_execution_id,
        )
        self.last_run = run
        if self.fail:
            record_failure(run, "network timeout")
            return ProductionPipelineResult(
                run,
                "failed",
                2,
                as_of,
                failed_stage="data_update",
                error_message="network timeout",
            )
        if dry_run:
            update_run_status(run, "success")
            return ProductionPipelineResult(run, "success", 0, as_of)
        publish_completed_run(
            self.root,
            as_of,
            run.run_id,
            status="success",
            existing_run=run,
        )
        return ProductionPipelineResult(
            run,
            "success",
            0,
            as_of,
            summary_path=self.root / "reports" / as_of / "production_summary.json",
        )


def make_scheduler(
    root: Path,
    store: ParquetDataStore,
    pipeline: FakePipeline,
    *,
    now: datetime,
) -> ProductionScheduler:
    return ProductionScheduler(
        settings=AppSettings(),
        raw_store=store,
        pipeline=pipeline,
        reports_root=root / "reports",
        runs_root=root / "runs",
        now=lambda: now,
        sleeper=lambda _: None,
    )


def calendar_store(root: Path, open_dates: tuple[str, ...]) -> ParquetDataStore:
    store = ParquetDataStore(root / "raw")
    store.write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame(
            {
                "exchange": ["SSE"] * len(open_dates),
                "cal_date": list(open_dates),
                "is_open": [1] * len(open_dates),
            }
        ),
    )
    return store


def publish_completed_run(
    root: Path,
    as_of: str,
    run_id: str,
    *,
    status: str,
    existing_run=None,
) -> None:
    run = existing_run or create_run(
        "pipeline production",
        runs_root=root / "runs",
        pipeline_type="production_daily",
        as_of=as_of,
        run_id=run_id,
    )
    report_dir = root / "reports" / as_of
    report_dir.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_REPORT_ARTIFACTS:
        (report_dir / name).write_bytes(b"fixture\n")
    observation = root / "reports" / "production_observation" / f"{as_of}.json"
    observation.parent.mkdir(parents=True, exist_ok=True)
    observation.write_text("{}\n", encoding="utf-8")
    artifacts = [str(report_dir / name) for name in REQUIRED_REPORT_ARTIFACTS]
    artifacts.append(str(observation))
    atomic_write_json(
        report_dir / "production_summary.json",
        {
            "artifact_name": "production_daily_summary",
            "as_of": as_of,
            "run_id": run.run_id,
            "artifacts": artifacts,
            "observation_log_path": str(observation),
        },
    )
    if status == "success":
        update_run_status(run, "success")
    else:
        record_failure(run, "fixture failure")


def read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value
