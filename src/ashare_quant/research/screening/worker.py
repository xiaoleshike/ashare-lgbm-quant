"""Run only a claimed task, outside the scheduler and its production lock."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from ashare_quant.config.settings import AppSettings, load_settings
from ashare_quant.data.exceptions import DataValidationError

from . import service
from .api import Client, screen_id, utc_now
from .evidence import Evidence
from .transport import ScreenError


def run_job(
    settings: AppSettings, as_of: str, run_id: str, identity: str, *, client: Client | None = None
) -> str:
    if settings.research.screening.mode != "automatic":
        return "DISABLED"
    now = (client.now() if client else utc_now()).astimezone(ZoneInfo("Asia/Shanghai"))
    if as_of != now.strftime("%Y%m%d") or now.time() < time.fromisoformat(
        settings.production.market_data_ready_time
    ):
        return "OUT_OF_WINDOW"
    if not re.fullmatch("[0-9a-f]{64}", identity):
        raise DataValidationError("invalid screening worker identity")
    queue = settings.paths.runs / "ai_screening" / "queue" / as_of / f"{identity}.json"
    service._guard_root(queue, settings.paths.runs)
    item = service._read(queue)
    batch = Evidence.model_validate(item["batch"])
    if (
        set(item) != {"as_of", "run_id", "screen_id", "batch"}
        or item["as_of"] != as_of
        or item["run_id"] != run_id
        or item["screen_id"] != identity
        or batch.run_id != run_id
        or batch.as_of != as_of
        or screen_id(settings.research.screening, batch) != identity
    ):
        raise DataValidationError("invalid screening job")
    # An account probe alone cannot qualify automated requests. Validate the
    # operator-selected pilot against the same generation protocol, even after expiry.
    pilot = settings.research.screening.pilot
    if pilot is None or pilot.as_of >= as_of:
        return "PILOT_REQUIRED"
    proof = service.load_report(settings, pilot.as_of, pilot.run_id, pilot.screen_id, now=now)
    if len(proof["picks"]) != 5 or datetime.fromisoformat(
        proof["completed_at"]
    ) >= datetime.fromisoformat(proof["batch"]["expires_at"]):
        return "PILOT_REQUIRED"
    report = service.execute(
        settings, as_of, run_id, client=client, expected_id=identity, scheduled_batch=batch
    )
    return str(report["status"])


def launch(config_path: Path, as_of: str, run_id: str, identity: str) -> str:
    """Use the installed package. Do not inherit secrets, proxies or Python overrides."""
    args = [
        sys.executable,
        "-I",
        "-m",
        "ashare_quant.research.screening.worker",
        "--config",
        str(config_path.resolve()),
        "--as-of",
        as_of,
        "--production-run-id",
        run_id,
        "--screen-id",
        identity,
    ]
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "LANG", "LC_ALL", "TZ"}}
    try:
        result = subprocess.run(  # noqa: S603 -- no shell, fixed interpreter and module
            args,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=510,
            check=False,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return "UNKNOWN"
    value = result.stdout.strip()
    allowed = (
        {"READY", "INSUFFICIENT", "EXPIRED"}
        if result.returncode == 0
        else {
            "OUT_OF_WINDOW",
            "UNKNOWN",
            "DISABLED",
            "REFUSED",
            "REVIEW_REQUIRED",
            "PROBE_REQUIRED",
            "PILOT_REQUIRED",
            "SCREEN_BUDGET_EXCEEDED",
            "RATE_LIMIT",
            "AUTH",
            "CREDENTIAL",
            "MODEL",
            "INCOMPLETE",
        }
    )
    return value if value in allowed else "WORKER_FAILED"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "as-of", "production-run-id", "screen-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        result = run_job(
            load_settings(args.config), args.as_of, args.production_run_id, args.screen_id
        )
    except ScreenError as exc:
        result = exc.code
    except Exception:
        result = "WORKER_FAILED"
    print(result)
    return 0 if result in {"READY", "INSUFFICIENT", "EXPIRED"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
