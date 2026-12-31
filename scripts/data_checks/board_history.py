"""Run one isolated backfill group, newest week first, keeping partial dates visible."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ashare_quant.config import load_settings
from ashare_quant.data.exceptions import DataIngestionError, DataValidationError
from ashare_quant.data.ingestion import DataIngestionService, build_store
from ashare_quant.data.security_coverage import covered_sessions
from ashare_quant.orchestration.lock import ProductionLockError, production_snapshot

GROUPS = {
    "light": (
        "ts_index",
        "ts_daily",
        "tdx_index",
        "tdx_daily",
        "ths_daily",
        "ths_hot",
        "limit_list_ths",
        "limit_list_d",
    ),
    "tdx_member": ("tdx_index", "tdx_member"),
    "ts_member": ("ts_index", "ts_member"),
}


def may_start(now: datetime, group: str, daytime_date: str | None) -> bool:
    """A dated light-only exception expires before production and cannot roll forward."""
    if daytime_date is None:
        return now.hour < 10 or now.hour >= 21
    return group == "light" and now.strftime("%Y%m%d") == daytime_date and now.time() < time(17, 30)


def _run(args: list[str], *, segment: bool) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "ashare_quant.cli", *args]
    print(shlex.join(cmd), flush=True)
    process = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=False)  # noqa: S603
    print(process.stdout, end="")
    print(f"task={process.returncode}", flush=True)
    if process.returncode not in ({0, 4} if segment else {0}):
        raise SystemExit(process.returncode if process.returncode in (2, 3) else 1)
    if not segment:
        return {}
    result: dict[str, Any] = json.loads(process.stdout)
    partial = process.returncode == 4
    if (
        result["segment_validation"] != ("PARTIAL" if partial else "PASS")
        or bool(result.get("quarantined")) != partial
    ):
        raise DataValidationError("inconsistent segment receipt")
    return result


def _reconcile(
    service: DataIngestionService,
    names: tuple[str, ...],
    first: str,
    last: str,
    days: tuple[str, ...],
    receipt: dict[str, Any],
) -> None:
    expected = {(g["dataset"], g["trade_date"]) for g in receipt.get("quarantined", [])}
    if set(receipt["datasets"]) != set(names):
        raise DataValidationError("unexpected dataset inventory")
    actual: set[tuple[str, str]] = set()
    for report in service.scan_gaps(names, first, last):
        counts = receipt["datasets"][report.dataset]
        if (
            report.skipped
            or report.expected_dates != len(days)
            or counts["fetched"]
            or counts["sessions"] != len(days) - len(report.missing_dates)
        ):
            raise DataValidationError(f"unexpected date coverage: {report.dataset}")
        actual.update((report.dataset, d) for d in report.missing_dates)
    if actual != expected:
        raise DataValidationError("stored gaps differ from quarantine")


def run(args: argparse.Namespace) -> int:
    config = "config/default.yaml"
    cfg = load_settings(config)
    raw, isolated = build_store(None, cfg), build_store(args.storage_root, cfg)
    names = GROUPS[args.group]
    cli = ["--config", config, "data", "--storage-root", str(isolated.root)]
    feeds = [arg for name in names for arg in ("--dataset", name)]
    lo, hi = date.fromisoformat(args.start_date), date.fromisoformat(args.end_date)
    if lo > hi:
        raise DataValidationError("inverted interval")
    plan = []
    with production_snapshot(cfg.paths.runs):
        while hi >= lo:
            start = max(lo, hi - timedelta(days=hi.weekday()))
            first, last = start.strftime("%Y%m%d"), hi.strftime("%Y%m%d")
            days = covered_sessions(raw, first, last)
            if days:
                plan.append((first, last, days))
            hi = start - timedelta(days=1)
    if not plan:
        raise DataValidationError("no verified sessions")
    print(f"segments={len(plan)} sessions={sum(len(d) for _, _, d in plan)}", flush=True)
    gaps: list[dict[str, Any]] = []
    for first, last, days in plan:
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        print(f"{now.isoformat()} segment={first}..{last} sessions={','.join(days)}", flush=True)
        if args.execute and not may_start(now, args.group, args.daytime_date):
            print(f"PAUSED before {first}..{last}; not complete; quarantined={len(gaps)}")
            return 3
        command = [
            *cli,
            "board-backfill",
            *feeds,
            "--start-date",
            first,
            "--end-date",
            last,
            "--quarantine-quote-gaps",
        ]
        if "ths_hot" in names:
            command.append("--quarantine-ranking-gaps")
        if args.execute:
            initial = _run([*command, "--execute"], segment=True)
        verified = _run(command, segment=True)
        if args.execute and initial.get("quarantined") != verified.get("quarantined"):
            raise DataValidationError("quarantine changed during verification")
        with production_snapshot(cfg.paths.runs):
            if any(covered_sessions(s, first, last) != days for s in (raw, isolated)):
                raise DataValidationError("calendar changed")
            _reconcile(DataIngestionService(cfg, isolated), names, first, last, days, verified)
        gaps.extend(verified.get("quarantined", []))
        print(f"reconciled={verified['segment_validation']} quarantined={len(gaps)}", flush=True)
    with production_snapshot(cfg.paths.runs):
        _run([*cli, "validate", *feeds], segment=False)
    print(json.dumps({"status": "PARTIAL" if gaps else "PASS", "quarantined": gaps}))
    return 4 if gaps else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--daytime-date",
        help="Operator-authorized light only: start segments on YYYYMMDD before 17:30 Shanghai.",
    )
    try:
        sys.exit(run(parser.parse_args()))
    except (DataIngestionError, ProductionLockError, ValueError, OSError) as exc:
        sys.exit(f"board history stopped: {exc}")
