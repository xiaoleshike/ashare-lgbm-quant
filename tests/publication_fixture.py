"""Isolate production lock paths and give synthetic legacy readers a run receipt."""

import json
from pathlib import Path

from ashare_quant.orchestration.publication import REQUIRED_REPORT_ARTIFACTS
from ashare_quant.utils.manifest import atomic_write_json


def isolated_config(root: Path) -> str:
    path = root / "cli.yaml"
    atomic_write_json(
        path, {"paths": {"runs": str(root / "runs"), "paper_trading": str(root / "paper")}}
    )
    return str(path)


def legacy_receipt(root: Path, day: str) -> None:
    folder = root / "reports" / day
    path = folder / "production_summary.json"
    summary = json.loads(path.read_bytes())
    for name in REQUIRED_REPORT_ARTIFACTS:
        if not (folder / name).exists():
            (folder / name).write_text("{}")
    observation = root / "reports" / "production_observation" / f"{day}.json"
    atomic_write_json(observation, {"as_of": day})
    summary["observation_log_path"] = str(observation)
    summary.setdefault("artifacts", [str(folder / name) for name in REQUIRED_REPORT_ARTIFACTS])
    atomic_write_json(path, summary)
    run_id = summary["run_id"]
    atomic_write_json(
        root / "runs" / day / run_id / "manifest.json",
        {"pipeline_type": "production_daily", "run_id": run_id, "as_of": day, "status": "success"},
    )
