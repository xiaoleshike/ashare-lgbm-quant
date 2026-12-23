"""Operator commands for checking and switching the feature adjustment release."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features.adjustment_release import (
    _prepare,
    hold_release,
    publish_release,
    restore_release,
)
from ashare_quant.features.adjustments import active_release, require
from ashare_quant.orchestration.lock import (
    configured_production_lock_path,
    production_lock,
    production_snapshot,
)


def add_adjustment_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    close = commands.add_parser(
        "adjustment-close",
        help="Preview or authorize the active repair for today's unpublished close.",
    )
    close.add_argument("--as-of", required=True, help="Current Shanghai trading date (YYYYMMDD).")
    close.add_argument("--expected-active", required=True, help="Exact installed version ID.")
    close.add_argument(
        "--apply-preview-sha256", help="Issue only the exact previewed authorization."
    )
    check = commands.add_parser(
        "adjustment-check", help="Validate the active release or rehearse a pinned candidate."
    )
    deploy = commands.add_parser(
        "adjustment-release", help="Publish or suspend an adjustment version under the writer lock."
    )
    for parser in (check, deploy):
        parser.add_argument("--candidate", type=Path)
        parser.add_argument("--digest")
    deploy.add_argument(
        "--expected-active",
        required=True,
        help="Current release identifier, or none for first deployment.",
    )
    modes = deploy.add_mutually_exclusive_group()
    modes.add_argument(
        "--restore", help="Verify and resume an explicit installed version from hold."
    )
    modes.add_argument(
        "--hold", action="store_true", help="Block prospective builds without deleting history."
    )


def run_adjustment_command(args: argparse.Namespace, settings: AppSettings) -> int:
    today = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    try:
        require(args.processed_root is None and args.storage_root is None, "use configured roots")
        if args.features_command == "adjustment-close":
            from ashare_quant.features.adjustment_close import authorize_close

            result = authorize_close(
                settings, args.as_of, args.expected_active, apply_preview=args.apply_preview_sha256
            )
            print(json.dumps(result))
            return 0
        require(bool(args.candidate) == bool(args.digest), "candidate and digest required together")
        if args.candidate:
            require(
                args.candidate.resolve().is_relative_to(settings.paths.reports.resolve()),
                "candidate outside reports",
            )
        if args.features_command == "adjustment-check":
            with production_snapshot(settings.paths.runs):
                if args.candidate:
                    with tempfile.TemporaryDirectory() as tmp:
                        release = _prepare(
                            Path(tmp) / "preview", settings, args.candidate, args.digest, today
                        )
                else:
                    current = active_release(settings.paths.processed_data)
                    if current is None:
                        raise DataValidationError("no active adjustment release")
                    release = current
        else:
            with production_lock(
                configured_production_lock_path(settings.paths.runs),
                command="features adjustment-release",
            ):
                if args.hold:
                    require(not args.candidate, "hold does not accept a candidate")
                    hold_release(settings, args.expected_active)
                    print("adjustment release on hold")
                    return 0
                if args.restore:
                    require(not args.candidate, "restore does not accept a candidate")
                    release = restore_release(settings, args.expected_active, args.restore)
                else:
                    require(args.candidate, "an explicit candidate and digest are required")
                    release = publish_release(
                        settings, args.candidate, args.digest, args.expected_active, today
                    )
        print(
            json.dumps(
                {
                    "version": release.version,
                    "effective_from": release.effective,
                    "candidate": release.metadata["candidate"],
                    "through": release.metadata["through"],
                    "sessions": len(release.metadata["sessions"]),
                }
            )
        )
        return 0
    except (DataValidationError, ValueError, KeyError, TypeError, OSError) as exc:
        print(f"adjustment command failed: {exc}", file=sys.stderr)
        return 2
