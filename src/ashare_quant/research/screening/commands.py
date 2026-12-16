"""Explicit opt-in CLI. The historical summary agent has no role here."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ashare_quant.config.settings import AppSettings


def add_screening_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    probe = commands.add_parser("screen-probe", help="Run or reuse one paid synthetic API check.")
    probe.add_argument("--manual", action="store_true", required=True)
    register = commands.add_parser("screen-register", help="Freeze future review criteria.")
    for flag, kind in (
        ("start", str),
        ("end", str),
        ("minimum-pairs", int),
        ("minimum-coverage", float),
        ("block-sessions", int),
        ("cost-stress-bps", float),
        ("max-drawdown", float),
    ):
        register.add_argument("--" + flag, type=kind, required=True)
    evaluate = commands.add_parser("screen-evaluate", help="Coverage and gated list diagnostics.")
    evaluate.add_argument("--study-id", required=True)
    evaluate.add_argument("--as-of", required=True)
    evaluate.add_argument("--attach-outcomes", action="store_true")
    for name in ("screen", "screen-status", "screen-validate"):
        command = commands.add_parser(name)
        command.add_argument("--as-of", required=True)
        command.add_argument("--production-run-id", required=True)
        if name == "screen":
            command.add_argument(
                "--resume-first",
                metavar="SCREEN_ID",
                help="Explicitly reuse the checked first round after an invalid v1 comparison.",
            )
            mode = command.add_mutually_exclusive_group(required=True)
            mode.add_argument("--dry-run", action="store_true", help="Local checks only.")
            mode.add_argument("--manual", action="store_true", help="Authorize one paid batch.")
        else:
            command.add_argument("--screen-id", required=True)


def _emit(result: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"batch", "reviews", "picks"}
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def run_screening_command(args: argparse.Namespace, settings: AppSettings) -> int:
    from ashare_quant.data.exceptions import DataValidationError
    from ashare_quant.orchestration.lock import ProductionLockError

    from . import service
    from .api import preview
    from .evidence import build_evidence
    from .transport import ScreenError

    command = args.research_agent_command
    if (
        args.reports_root is not None
        and Path(args.reports_root).resolve() != settings.paths.reports.resolve()
    ):
        print("SCREEN_CONFIGURED_ROOT_REQUIRED", file=sys.stderr)
        return 2
    if getattr(args, "manual", False):
        settings.research.screening = settings.research.screening.model_copy(
            update={"mode": "manual"}
        )
    try:
        if command in {"screen-register", "screen-evaluate"}:
            from . import study

            policy = service.PROJECT_ROOT / "config" / "research_policy.yaml"
            if command == "screen-register":
                design = study.Design.model_validate(
                    {name: getattr(args, name) for name in study.Design.model_fields}
                )
                _emit(study.register(settings, design, policy))
            else:
                _emit(
                    study.evaluate(
                        settings, args.study_id, args.as_of, policy, attach=args.attach_outcomes
                    )
                )
            return 0
        if command == "screen-probe":
            receipt = service.probe(settings)
            _emit(
                {
                    "status": "PROBE_OK",
                    "model": receipt.reply.model,
                    "elapsed_ms": receipt.elapsed_ms,
                    "micro_usd": receipt.micro_usd,
                    "input_tokens": receipt.reply.input_tokens,
                    "output_tokens": receipt.reply.output_tokens,
                }
            )
            return 0
        source = (settings, args.as_of, args.production_run_id)
        if command == "screen-status":
            result = service.status(*source, args.screen_id)
        elif command == "screen-validate":
            result = service.load_report(*source, args.screen_id)
        elif args.dry_run and args.resume_first is not None:
            from .recovery import preview_recovery

            result = preview_recovery(settings, build_evidence(*source), args.resume_first)
        elif args.dry_run:
            result = preview(settings.research.screening, build_evidence(*source))
        else:
            result = service.execute(*source, resume_first=args.resume_first)
        _emit(result)
        return 0
    except ScreenError as exc:
        print(f"SCREEN_{exc.code}", file=sys.stderr)
    except ProductionLockError:
        print("SCREEN_BUSY", file=sys.stderr)
    except (DataValidationError, OSError, ValueError, KeyError, TypeError) as exc:
        reason = service.failure_code(exc)
        print(f"SCREEN_CHECK_FAILED {reason}", file=sys.stderr)
    return 2
