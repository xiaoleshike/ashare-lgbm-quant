"""One immutable completion of an explicitly pinned observation prefix."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256

ROOT = "performance_observation_supplements"
POLICY = "complete_frozen_backlog_v1"
MAX_GROUPS = 12


def observation_directories(
    root: Path, as_of: str, *, include_supplement: bool = False
) -> list[tuple[str, Path]]:
    """Preserve each original cutoff. Its supplement enters subsequent cutoffs only."""
    extra = root.parent / ROOT
    if extra.is_symlink() or root.is_symlink():
        raise DataValidationError("redirected observation root")
    result: list[tuple[str, Path]] = []
    for folder, suffix in ((root, ""), (extra, "+supplement")):
        if not folder.exists():
            continue
        for path in folder.iterdir():
            if path.is_symlink():
                raise DataValidationError("redirected observation directory")
            if not path.is_dir():
                continue
            day = path.name
            if len(day) != 8 or not day.isdigit():
                raise DataValidationError("invalid observation directory")
            if day > as_of or (suffix and day == as_of and not include_supplement):
                continue
            if suffix and not (root / day).is_dir():
                raise DataValidationError("orphan observation supplement")
            result.append((day + suffix, path))
    return sorted(result)


def parent_manifest(reports: Path, day: str, digest: str) -> dict[str, Any]:
    from ashare_quant.orchestration.shadow_qualification import read_qualification_object

    path = reports / "performance_observation" / day / "manifest.json"
    if (
        path.parent.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or file_sha256(path) != digest
    ):
        raise DataValidationError("observation supplement parent hash differs")
    parent = read_qualification_object(path)
    if (
        parent.get("observation_as_of") != day
        or parent.get("schema_version") != 2
        or parent.get("shadow_selection", {}).get("policy") != "oldest_pending_signal_first_v1"
        or not parent.get("coverage", {}).get("backlog_rows")
    ):
        raise DataValidationError("supplement requires an existing screened backlog")
    return parent


def signal_groups(days: set[str], size: int) -> list[list[str]]:
    ordered = sorted(days)
    if not 1 <= size <= 8 or not 1 <= len(days) <= MAX_GROUPS * size:
        raise DataValidationError("supplement exceeds bounded signal groups")
    return [ordered[i : i + size] for i in range(0, len(days), size)]


def verify_supplement(
    reports: Path, manifest: dict[str, Any], days: set[str], qualifications: dict[str, Any]
) -> None:
    plan = manifest["shadow_selection"]
    day = manifest["observation_as_of"]
    parent = parent_manifest(reports, day, plan.get("parent_manifest_sha256", ""))
    coverage = manifest["coverage"]
    original = parent["coverage"]
    before = parent["shadow_selection"]
    if (
        manifest["label_generation"].get("adjustment_policy") != "quoted_reference_chain_v1"
        or not re.fullmatch("[a-f0-9]{64}", str(plan.get("input_generation")))
        or not re.fullmatch("[a-f0-9]{64}", str(plan.get("preview_sha256")))
        or plan.get("signal_groups") != signal_groups(days, plan["batch_signal_dates"])
        or manifest["history_observation_hashes"].get(day) != parent["observation_hash"]
        or manifest["calendar_hash"] != parent["calendar_hash"]
        or manifest["config_hash"] != parent["config_hash"]
        or manifest["label_generation"]["settings"] != parent["label_generation"]["settings"]
        or plan["shadow_inventory_hash"] != before["shadow_inventory_hash"]
        or plan["screened"].keys() != before["screened"].keys()
        or any(
            item[key] != before["screened"][date][key]
            for date, item in plan["screened"].items()
            for key in ("artifact_id", "manifest_sha256", "decision_hash", "mature")
        )
        or coverage["backlog_rows"] != 0
        or coverage["total_mature_rows"] != original["total_mature_rows"]
        or coverage["new_mature_rows"] != original["backlog_rows"]
    ):
        raise DataValidationError("observation supplement differs from pinned backlog")
    # Rebuild the preview from the frozen receipt, including screened dates
    # which contributed no rows. Never substitute today's input generation.
    preview = {
        "qualification_counts": {
            date: {key: item[key] for key in ("mature", "observed", "selected")}
            for date, item in plan["screened"].items()
        },
        "qualifications": qualifications,
        "shadow_inventory_hash": plan["shadow_inventory_hash"],
        "policy": POLICY,
        "as_of": day,
        "parent_manifest_sha256": plan["parent_manifest_sha256"],
        "signal_groups": plan["signal_groups"],
        "input_generation": plan["input_generation"],
        "previously_observed_rows": coverage["previously_observed_rows"],
        "planned_rows": coverage["new_mature_rows"],
        "total_mature_rows": coverage["total_mature_rows"],
        "history": manifest["history_observation_hashes"],
    }
    if canonical_payload_hash(preview) != plan["preview_sha256"]:
        raise DataValidationError("observation supplement preview hash differs")
