"""Explicit admission of whole reviewed Shadow bundles for observation only."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import (
    canonical_payload_hash,
    file_sha256,
    read_complete_manifest,
)
from ashare_quant.monitoring.performance_observation.lineage import (
    build_model_lineage,
    validate_model_lineage,
)
from ashare_quant.monitoring.performance_observation.supplement import (
    POLICY,
    ROOT,
    observation_directories,
    verify_supplement,
)
from ashare_quant.monitoring.performance_observation.timing import TimingLedger
from ashare_quant.monitoring.performance_observation.validation import normalize_shadow_lineage
from ashare_quant.orchestration.lock import (
    configured_production_lock_path,
    production_runs_root,
    production_snapshot,
)
from ashare_quant.orchestration.publication_access import _owner

type Record = dict[str, Any]
type Reviews = dict[str, Record]


def input_generation(settings: AppSettings) -> str:
    """Detect independent ingestion writes during a build, including partition changes."""
    raw = settings.paths.parquet_store
    roots = {
        name: raw / name
        for name in ("trade_cal", "daily", "adj_factor", "stk_limit", "index_daily")
    }
    roots["universe"] = settings.paths.processed_data / "universe_daily"
    inventory = {
        name: {str(p.relative_to(root)): file_sha256(p) for p in root.rglob("*.parquet")}
        for name, root in roots.items()
    }
    mapping = settings.security_identity.mapping_path
    inventory["security_identity"] = {"mapping": file_sha256(mapping)} if mapping.is_file() else {}
    return canonical_payload_hash(inventory)


def require_roots(settings: AppSettings, reports: Path, runs: Path | None) -> None:
    paths = settings.paths
    if (
        reports.absolute() != paths.reports.absolute()
        or runs is None
        or runs.absolute() != production_runs_root(paths.paper_trading).absolute()
        or configured_production_lock_path(paths.runs).is_symlink()
        or (reports / "performance_observation").is_symlink()
        or (reports / ROOT).is_symlink()
    ):
        raise DataValidationError("Shadow qualification requires configured observation roots")


@contextmanager
def monitoring_snapshot(settings: AppSettings, as_of: str) -> Iterator[None]:
    """Do not open a shared lock inside an existing locked monitoring stage."""
    active = _owner(settings.paths.reports, as_of)
    if active is not None:
        if (
            active.lock.path.absolute()
            != configured_production_lock_path(settings.paths.runs).absolute()
        ):
            raise DataValidationError("Shadow qualification writer lock mismatch")
        yield
    else:
        with production_snapshot(settings.paths.runs):
            yield


def rebuild(settings: AppSettings, pins: tuple[str, ...], as_of: str) -> Reviews:
    """Called only inside the configured snapshot/writer lock."""
    from ashare_quant.orchestration.shadow_qualification import approved_shadows_under_lock

    try:
        reviews = approved_shadows_under_lock(settings, pins)
        if not reviews or any(day > as_of for day in reviews):
            raise DataValidationError("missing or future Shadow qualification")
        return reviews
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, OSError) as exc:
        raise DataValidationError(f"invalid Shadow qualification: {exc}") from exc


def bindings(reviews: Reviews, days: set[str]) -> Reviews:
    return {
        day: dict(
            artifact_id=r["artifact_id"],
            manifest_sha256=r["review_manifest_sha256"],
            proposal_hash=r["proposal_hash"],
            decision_hash=r["decision_hash"],
            incident_hash=r["incident_hash"],
            production_run_id=r["production_run_id"],
            shadow_run_id=r["shadow_run_id"],
            shadow_manifest_sha256=r["manifest_sha256"],
            parquet_file_sha256=r["parquet_file_sha256"],
        )
        for day, r in reviews.items()
        if day in days
    }


def _registered_conflicts(reports: Path) -> Iterator[tuple[str, str]]:
    from ashare_quant.orchestration.shadow_qualification import read_qualification_object

    root = reports / "production_publication_incidents"
    for path in root.glob("production_publication_incident_*/manifest.json"):
        key = read_qualification_object(path)["logical_identity"]
        yield key["signal_date"], key["original_production_run_id"]


def aggregate_blocker(reports: Path, as_of: str) -> str | None:
    """Metrics are cumulative. Clearing the queue does not expand the grant."""
    from ashare_quant.orchestration.shadow_qualification import read_qualification_object

    conflicts = set(_registered_conflicts(reports))
    root = reports / "performance_observation"
    for key, folder in observation_directories(root, as_of):
        day = folder.name
        if key != day:
            return "SHADOW_OBSERVATION_ONLY: cumulative metrics include a supplement"
        path = folder / "manifest.json"
        if not path.is_file() or folder.is_symlink() or path.is_symlink():
            raise DataValidationError("missing or redirected observation manifest")
        batch = read_qualification_object(path)
        if batch.get("observation_as_of") != day:
            raise DataValidationError("observation cutoff differs from directory")
        if (
            "shadow_qualifications" in batch
            or any(
                item["selected"]
                for item in batch.get("shadow_selection", {}).get("screened", {}).values()
            )
            or any(
                (row["signal_date"], row["source"]["production_run_id"]) in conflicts
                for row in batch.get("shadow_timing", {}).get("records", [])
            )
        ):
            return "SHADOW_OBSERVATION_ONLY: cumulative metrics include restricted evidence"
        if day == as_of and batch.get("coverage", {}).get("backlog_rows", 0):
            return "observation backlog remains"
    return None


def verify_batch_prefix(manifest: Record, timing: TimingLedger) -> None:
    """Validate historical counters against observations already replayed, before this batch."""
    if "shadow_selection" not in manifest:
        return
    prior: dict[str, int] = {}
    for item in timing.records:
        day = item["signal_date"]
        prior[day] = prior.get(day, 0) + item["rows"]
    if manifest["coverage"]["previously_observed_rows"] != sum(prior.values()) or any(
        item["observed"] != prior.get(day, 0)
        for day, item in manifest["shadow_selection"]["screened"].items()
    ):
        raise DataValidationError("Shadow screening counts differ from observation history")


def verify_bindings(
    reports: Path, frame: pd.DataFrame, manifest: Record, reviews: Reviews | None
) -> None:
    """Reconcile consumed dates and prediction projections, not just their manifest hashes."""
    days = set(frame.signal_date.astype(str))
    expected = bindings(reviews or {}, days)
    if "shadow_selection" in manifest:
        selection = manifest["shadow_selection"]
        if (
            not isinstance(selection, dict)
            or selection.get("policy") not in ("oldest_pending_signal_first_v1", POLICY)
            or type(selection.get("batch_signal_dates")) is not int
            or not 1 <= selection["batch_signal_dates"] <= 8
            or (selection["policy"] != POLICY and len(days) > selection["batch_signal_dates"])
            or not re.fullmatch("[0-9a-f]{64}", str(selection.get("shadow_inventory_hash")))
            or not isinstance(selection.get("screened"), dict)
            or not selection["screened"]
            or (
                len(days) < selection["batch_signal_dates"] and manifest["coverage"]["backlog_rows"]
            )
            or not expected.keys() <= selection["screened"].keys()
            or manifest.get("schema_version") != 2
        ):
            raise DataValidationError("invalid Shadow recovery selection")
        for day, item in selection["screened"].items():
            review = (reviews or {}).get(day)
            if (
                not isinstance(item, dict)
                or not review
                or day > manifest["observation_as_of"]
                or item.get("artifact_id") != review["artifact_id"]
                or item.get("manifest_sha256") != review["review_manifest_sha256"]
                or item.get("decision_hash") != review["decision_hash"]
                or any(
                    type(item.get(k)) is not int or item[k] < 0
                    for k in ("mature", "observed", "selected")
                )
                or item["mature"] < item["observed"] + item["selected"]
                or item["selected"] != int(frame.signal_date.eq(day).sum())
                or (item["selected"] and item["mature"] != item["observed"] + item["selected"])
                or (
                    not item["selected"]
                    and item["mature"] > item["observed"]
                    and (not days or day < max(days))
                )
            ):
                raise DataValidationError("inconsistent Shadow recovery counts or pins")
        if selection["policy"] == POLICY:
            verify_supplement(
                reports, manifest, days, bindings(reviews or {}, set(selection["screened"]))
            )
    # A registered conflict is a veto, not a way to discover or pick an approval.
    # In particular, deleting the admission from a rehashed manifest must not
    # make its rows ordinary again. Match the original run, not just the date.
    for day, run_id in _registered_conflicts(reports):
        if (
            day in days
            and day not in expected
            and frame.loc[frame.signal_date.eq(day), "production_run_id"].eq(run_id).any()
        ):
            raise DataValidationError("unbound registered Shadow conflict")
    if not expected and "shadow_qualifications" not in manifest:
        return
    if (
        not reviews
        or not expected
        or manifest.get("shadow_qualifications") != expected
        or manifest.get("schema_version") != 2
        or "lineage_contract" not in manifest
        or "shadow_timing" not in manifest
    ):
        raise DataValidationError("missing or mismatched Shadow qualification bindings")
    for day, binding in expected.items():
        directory = reports / "shadow_predictions" / day
        shadow = read_complete_manifest(directory)
        digest = binding["parquet_file_sha256"]
        if shadow is None or manifest["shadow_prediction_hashes"].get(day) != digest:
            raise DataValidationError("qualified Shadow source differs")
        rows = frame.loc[frame.signal_date.eq(day)]
        if not rows.entry_date.eq(reviews[day]["entry_date"]).all():
            raise DataValidationError("qualified Shadow entry date differs")
        models = build_model_lineage(
            normalize_shadow_lineage(pd.read_parquet(directory / "predictions.parquet")),
            [dict(shadow, source_signal_date=day, source_key=day)],
            {day: digest},
        )
        validate_model_lineage(rows, {model["model_id"]: model for model in models})
        records = [r for r in manifest["shadow_timing"]["records"] if r["signal_date"] == day]
        if not records or any(r["status"] != "ON_TIME" for r in records):
            raise DataValidationError("qualified Shadow timing differs")


def recorded_reviews(settings: AppSettings, directories: Iterable[Path], as_of: str) -> Reviews:
    """Revalidate screening receipts too. Only actual consumption grants a binding."""
    from ashare_quant.orchestration.shadow_qualification import read_qualification_object

    pins: dict[str, str] = {}
    for folder in directories:
        manifest = read_qualification_object(folder / "manifest.json")
        recorded = manifest.get("shadow_qualifications", {})
        selection = manifest.get("shadow_selection", {})
        if (
            not isinstance(recorded, dict)
            or not isinstance(selection, dict)
            or not isinstance(selection.get("screened", {}), dict)
        ):
            raise DataValidationError("invalid Shadow qualification inventory")
        for day, binding in (*recorded.items(), *selection.get("screened", {}).items()):
            if not isinstance(binding, dict) or not all(
                isinstance(binding.get(k), str) for k in ("artifact_id", "manifest_sha256")
            ):
                raise DataValidationError("invalid Shadow qualification pin")
            pin = binding["artifact_id"] + ":" + binding["manifest_sha256"]
            if pins.setdefault(day, pin) != pin:
                raise DataValidationError("inconsistent Shadow qualifications in history")
    reviews = rebuild(settings, tuple(pins.values()), as_of) if pins else {}
    if reviews.keys() != pins.keys():
        raise DataValidationError("recorded Shadow qualification dates differ")
    return reviews
