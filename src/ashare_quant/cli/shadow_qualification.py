"""Offline Shadow conflict evidence commands; no production pipeline dispatch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError


def add_parsers(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    proposal = commands.add_parser(
        "shadow-qualification-propose",
        help="Propose a whole original Shadow bundle from one incident.",
    )
    proposal.add_argument("--incident", type=Path, required=True)
    proposal.add_argument("--incident-manifest-sha256", required=True)
    review = commands.add_parser(
        "shadow-qualification-review",
        help="Record a separate human decision on one pinned proposal.",
    )
    review.add_argument("--proposal", type=Path, required=True)
    review.add_argument("--proposal-manifest-sha256", required=True)
    review.add_argument("--decision", type=Path, required=True)
    verify = commands.add_parser(
        "shadow-qualification-validate", help="Reconstruct an exact Shadow qualification artifact."
    )
    verify.add_argument("--artifact", type=Path, required=True)


def run(settings: AppSettings, args: argparse.Namespace) -> int:
    from ashare_quant.backtest.continuous_source import file_hash
    from ashare_quant.orchestration.shadow_qualification import (
        propose,
        read_qualification_object,
        review,
        validate_qualification,
    )

    try:
        if args.pipeline_command == "shadow-qualification-validate":
            summary = validate_qualification(settings, args.artifact)
            print(json.dumps({"validation": "PASS", **summary}))
            return 0
        if args.pipeline_command == "shadow-qualification-propose":
            path = propose(settings, args.incident, args.incident_manifest_sha256)
        else:
            data = read_qualification_object(args.decision)
            path = review(settings, args.proposal, args.proposal_manifest_sha256, data)
        print(
            json.dumps(
                {
                    "artifact": str(path.absolute()),
                    "manifest_sha256": file_hash(path / "manifest.json"),
                }
            )
        )
    except (DataValidationError, ValueError, OSError) as exc:
        print(f"shadow qualification invalid: {exc}", file=sys.stderr)
        return 2
    return 0
