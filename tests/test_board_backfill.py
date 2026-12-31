"""A bounded backfill can resume from checked days, not from a maximum date."""

import json
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from scripts.data_checks import board_history

from ashare_quant import cli
from ashare_quant.config import load_settings
from ashare_quant.data.board_backfill import backfill_boards
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError, TushareRequestError
from ashare_quant.orchestration.lock import configured_production_lock_path, production_lock
from test_board_ingestion import FIRST, NEXT, service


def test_cli_isolated_only_and_locked(tmp_path, monkeypatch, capsys):
    settings = load_settings("config/default.yaml")
    settings.paths.runs = tmp_path / "runs"
    root = tmp_path / "pilot"
    svc, client, _ = service(root)
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "DataIngestionService", lambda *args, **kwargs: svc)
    args = ["board-backfill", "--dataset", "ts_daily", "--start-date", FIRST, "--end-date", NEXT]
    command = ["data", "--storage-root", str(root), *args]
    assert cli.main(["data", *args, "--execute"]) == 2
    assert cli.main(command) == 2
    with production_lock(configured_production_lock_path(settings.paths.runs)):
        assert cli.main([*command, "--execute"]) == 3
    assert not client.calls
    assert cli.main([*command, "--execute"]) == 0
    client.calls.clear()
    assert cli.main(command) == 0
    assert not client.calls
    assert '"segment_validation": "PASS"' in capsys.readouterr().out


def test_board_cli_uses_https_for_calendar_and_slices(tmp_path, monkeypatch):
    from pydantic import SecretStr

    settings = load_settings("config/default.yaml")
    settings.paths.runs = tmp_path / "runs"
    settings.tushare_token = SecretStr("fixture")
    settings.data.retry_attempts = 1
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(
        "ashare_quant.data.tushare_client.ts.pro_api", lambda *_: pytest.fail("SDK")
    )
    _, fake, _ = service(tmp_path)

    def post(body):
        assert bool(body["fields"]) == (body["api_name"] == "trade_cal")
        return fake.query(body["api_name"], **body["params"])

    monkeypatch.setattr("ashare_quant.data.research_transport._post", post)
    args = [
        "data",
        "--storage-root",
        str(tmp_path / "pilot"),
        "board-backfill",
        "--dataset",
        "ts_member",
        "--start-date",
        FIRST,
        "--end-date",
        FIRST,
    ]
    assert cli.main([*args, "--execute"]) == 0
    assert [name for name, _ in fake.calls] == ["trade_cal", "ts_index", "ts_member"]
    fake.calls.clear()
    assert cli.main(args) == 0
    assert not fake.calls

    def truncated(body):
        response = post(body)
        if body["api_name"] == "ts_index":
            response.attrs["has_more"] = True
        return response

    monkeypatch.setattr("ashare_quant.data.research_transport._post", truncated)
    args[2] = str(tmp_path / "truncated")
    assert cli.main([*args, "--execute"]) != 0
    assert [name for name, _ in fake.calls] == ["trade_cal", "ts_index"]
    assert not (tmp_path / "truncated" / ".board-checkpoints").exists()


@pytest.mark.parametrize(
    "link", ["trade_cal", "ts_index", "ts_daily/year=2025/month=03", ".board-checkpoints/ts_daily"]
)
def test_redirected_segment_rejected_before_fetch_or_write(tmp_path, link):
    root = tmp_path / "pilot"
    protected = tmp_path / "protected"
    protected.mkdir()
    target = root / link
    target.parent.mkdir(parents=True)
    target.symlink_to(protected, target_is_directory=True)
    svc, client, _ = service(root)
    with pytest.raises(DataValidationError, match="redirected"):
        backfill_boards(svc, ("ts_daily",), FIRST, NEXT, execute=True)
    assert not client.calls
    assert not list(protected.iterdir())


def test_resume_after_interruption_and_read_back(tmp_path):
    svc, client, store = service(tmp_path)
    spec = get_dataset_spec("ts_member")

    def interrupt(name, params, rows):
        if name == spec.name and params["trade_date"] == NEXT:
            raise TushareRequestError("timeout")
        return rows

    client.override = interrupt
    with pytest.raises(TushareRequestError):
        backfill_boards(svc, (spec.name,), FIRST, NEXT, execute=True)
    assert not store.status(spec).exists
    client.override = None
    client.calls.clear()
    report = backfill_boards(svc, (spec.name,), FIRST, NEXT, execute=True)
    assert report["ts_member"] == {"sessions": 2, "rows": 6, "fetched": 1}
    assert report["ts_index"]["fetched"] == 0
    assert all(e == spec.name and p["trade_date"] == NEXT for e, p in client.calls)
    client.calls.clear()
    for execute in (False, True):
        assert (
            backfill_boards(svc, (spec.name,), FIRST, NEXT, execute=execute)[spec.name]["fetched"]
            == 0
        )
    path = next(store.dataset_dir(spec).rglob("*.parquet"))
    pd.read_parquet(path).iloc[:-1].to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="mismatch"):
        backfill_boards(svc, (spec.name,), FIRST, NEXT, execute=True)
    assert not client.calls


@pytest.mark.parametrize("member", ["dc_member", "ts_member"])
def test_checkpoint_damage_never_triggers_refetch(tmp_path, member, request):
    archived = member == "dc_member"
    if archived:
        restore = request.getfixturevalue("legacy_eastmoney")
    svc, client, _ = service(tmp_path)
    backfill_boards(svc, (member,), FIRST, FIRST, execute=True)
    assert sum(e == member.replace("_member", "_index") for e, _ in client.calls) == 1
    if archived:
        restore()
    assert backfill_boards(svc, (member,), FIRST, FIRST)[member]["fetched"] == 0
    path = tmp_path / ".board-checkpoints" / member / FIRST / "slice.parquet"
    path.write_bytes(b"broken")
    client.calls.clear()
    with pytest.raises(DataValidationError, match="checkpoint"):
        backfill_boards(svc, (member,), FIRST, FIRST, execute=not archived)
    assert not client.calls


def test_read_only_missing_calendar_no_http_and_bounded(tmp_path):
    svc, client, _ = service(tmp_path)
    with pytest.raises(DataValidationError, match="trade_cal"):
        backfill_boards(svc, ("ts_daily",), FIRST, NEXT)
    for name, start in [("daily", FIRST), ("ts_daily", "20250301")]:
        with pytest.raises(DataValidationError):
            backfill_boards(svc, (name,), start, NEXT, execute=True)
    assert not client.calls


def test_missing_day_not_marked_complete(tmp_path):
    svc, client, store = service(tmp_path)
    client.override = lambda e, p, rows: [] if e == "ths_daily" else rows
    with pytest.raises(DataValidationError):
        backfill_boards(svc, ("ths_daily",), FIRST, FIRST, execute=True)
    assert not store.status(get_dataset_spec("ths_daily")).exists
    assert not (tmp_path / ".board-checkpoints" / "ths_daily" / FIRST).exists()


@pytest.mark.parametrize("case", ["partial", "unreported", "hard", "changed", "daytime"])
def test_history_driver_only_advances_past_reconciled_gaps(tmp_path, monkeypatch, case):
    cfg = load_settings("config/default.yaml")
    cfg.paths.runs = tmp_path / "runs"
    cfg.paths.parquet_store = tmp_path / "raw"
    with production_lock(configured_production_lock_path(cfg.paths.runs)):
        pass
    raw, _, _ = service(cfg.paths.parquet_store)
    raw.init(("trade_cal",), FIRST, NEXT)
    local, _, store = service(tmp_path / "isolated")
    local.init(("ts_index",), FIRST, NEXT)
    local.init(("ts_daily",), FIRST, FIRST)
    monkeypatch.setattr(board_history, "load_settings", lambda _: cfg)
    monkeypatch.setitem(board_history.GROUPS, "light", ("ts_index", "ts_daily"))
    now = datetime.fromisoformat("2026-01-01T10:00" if case == "daytime" else "2026-01-01T22:00")
    monkeypatch.setattr(board_history, "datetime", SimpleNamespace(now=lambda zone: now))
    calls = []

    def invoke(cmd, **kwargs):
        calls.append(cmd)
        if case == "hard":
            return SimpleNamespace(returncode=2, stdout="")
        if "validate" in cmd:
            return SimpleNamespace(returncode=0, stdout="")
        partial = NEXT in cmd and case != "unreported"
        report = {
            "segment_validation": "PARTIAL" if partial else "PASS",
            "datasets": {
                "ts_index": {"sessions": 1, "fetched": 0},
                "ts_daily": {"sessions": int(not partial), "fetched": 0},
            },
        }
        if partial:
            report["quarantined"] = [
                {
                    "dataset": "ts_daily",
                    "trade_date": NEXT,
                    "capture_id": "other" if case == "changed" and "--execute" not in cmd else "id",
                }
            ]
        return SimpleNamespace(returncode=4 if partial else 0, stdout=json.dumps(report))

    monkeypatch.setattr(board_history.subprocess, "run", invoke)
    args = SimpleNamespace(
        start_date=FIRST,
        end_date=NEXT,
        storage_root=store.root,
        group="light",
        execute=True,
        daytime_date=None,
    )
    if case == "daytime":
        assert board_history.run(args) == 3 and not calls
    elif case == "hard":
        with pytest.raises(SystemExit, match="2"):
            board_history.run(args)
        assert len(calls) == 1
    elif case in {"changed", "unreported"}:
        with pytest.raises(DataValidationError):
            board_history.run(args)
        assert len(calls) == 2
    else:
        assert board_history.run(args) == 4
        assert len(calls) == 5
        assert [cmd[cmd.index("--start-date") + 1] for cmd in calls[:-1]] == [
            NEXT,
            NEXT,
            FIRST,
            FIRST,
        ]
        assert "validate" in calls[-1]


def test_board_history_daytime_scope():
    early = datetime.fromisoformat("2026-01-01T17:29:59+08:00")
    assert board_history.may_start(early, "light", "20260101")
    assert not board_history.may_start(early, "light", None)
    assert not board_history.may_start(early, "ts_member", "20260101")
    assert not board_history.may_start(early, "light", "20251231")
    assert not board_history.may_start(early.replace(minute=30), "light", "20260101")
    assert not board_history.may_start(early.replace(hour=21), "light", "20260101")
    assert board_history.may_start(early.replace(hour=21), "light", None)
