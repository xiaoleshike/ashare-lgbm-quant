"""Publish immutable feature-only adjustments under the production writer lock."""

from __future__ import annotations

import re
import shutil
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.features.adjustments import (
    KEYS,
    POLICY,
    ROOT,
    Record,
    Release,
    active_release,
    authenticated,
    breaks,
    calendar_days,
    digest,
    document,
    load_version,
    repaired_rows,
    require,
    session_hashes,
    source_rows,
    validate_files,
    verify_probe,
)
from ashare_quant.utils.manifest import atomic_write_json, file_sha256, read_manifest


def _parent(
    settings: AppSettings, start: str, through: str, today: str
) -> tuple[pd.DataFrame, str, list[str]]:
    store = ParquetDataStore(settings.paths.parquet_store)
    resolver = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
    require(start <= through <= today, "invalid source cutoff")
    stop = (date.fromisoformat(today) + timedelta(days=31)).strftime("%Y%m%d")
    calendar = store.read_dataset(get_dataset_spec("trade_cal"), start, stop)
    current = calendar[calendar.exchange.eq(settings.data.calendar_exchange)]
    future = current[current.cal_date.gt(today) & current.is_open.astype(str).isin(["1", "1.0"])]
    require(not future.empty, "missing next open")
    effective = str(future.cal_date.min())
    days = calendar_days(calendar, settings.data.calendar_exchange, start, effective)
    require(len(days) >= 2 and days[-2] == through, "parent must end on last completed session")

    def load(name: str) -> pd.DataFrame:
        raw = store.read_dataset(get_dataset_spec(name), start, through)
        return resolver.canonicalize_frame(raw, name)

    return source_rows(load("daily"), load("adj_factor"), days[:-1]), effective, days[:-1]


def _validate_patch(rows: pd.DataFrame, patch: pd.DataFrame, candidate: Record) -> None:
    require(
        not patch.empty
        and not patch.duplicated(KEYS).any()
        and len(patch) == candidate["row_count"]
        and len(rows) == candidate["original_keys"]
        and int(rows.close.notna().sum()) == candidate["quoted_rows"]
        and patch.adj_factor.gt(0).all()
        and np.isfinite(patch.adj_factor).all()
        and patch.source_ts_code.eq(patch.original_source_ts_code).all()
        and patch.trade_date.isin(rows.trade_date.unique()).all()
        and sorted(patch.ts_code.unique()) == candidate["selected_codes"]
        and int(patch.adj_factor.ne(patch.original_factor).sum()) == candidate["changed_rows"],
        "invalid adjustment patch coverage or source identity",
    )
    old = breaks(rows)
    require(
        len(old) == candidate["old_breaks"]
        and candidate["new_breaks"] == 0
        and sorted(old.ts_code.unique()) == candidate["selected_codes"],
        "approved set differs from the original conflicts",
    )


def _prepare(
    stage: Path, settings: AppSettings, candidate_dir: Path, expected: str, today: str
) -> Release:
    """Authenticate a complete candidate and the actual live parent before enabling."""
    require(not candidate_dir.is_symlink(), "redirected candidate")
    approved = authenticated(candidate_dir / "manifest.json", expected)
    resolver = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
    require(
        approved["policy"] == POLICY
        and approved["mapping_hash"] == resolver.mapping_hash
        and set(approved["files"]) == {"patch.parquet", "evidence.json"},
        "unsupported policy, mapping or files",
    )
    validate_files(candidate_dir, approved["files"])
    stage.mkdir()
    for name in ["patch.parquet", "evidence.json", "manifest.json"]:
        shutil.copyfile(
            candidate_dir / name, stage / ("candidate.json" if name == "manifest.json" else name)
        )
    validate_files(stage, approved["files"])
    evidence = document(stage / "evidence.json")
    start, through = approved["start_date"], approved["end_date"]
    raw = settings.paths.parquet_store
    files = evidence["raw"]
    # Bind every partition contributing to this interval, independent of host prefixes.
    for dataset in ("trade_cal", "daily", "adj_factor"):
        store = ParquetDataStore(raw)
        paths = store._dataset_files_for_range(get_dataset_spec(dataset), start, through)
        require(paths, f"missing parent partitions for {dataset}")
        for path in paths:
            name = "raw/" + path.relative_to(raw).as_posix()
            require(
                not path.is_symlink() and name in files and file_sha256(path) == files[name],
                f"candidate parent differs at {name}",
            )
    parent, effective, days = _parent(settings, start, through, today)
    require(days == evidence["sessions"], "candidate session coverage changed")
    patch = pd.read_parquet(stage / "patch.parquet")
    _validate_patch(parent, patch, approved)
    corrected = repaired_rows(parent, patch, through)
    verify_probe(settings, corrected, tuple(days[-2:]))
    parent.to_parquet(stage / "parent.parquet", index=False)
    bindings = session_hashes(parent)
    require(
        session_hashes(pd.read_parquet(stage / "parent.parquet")) == bindings, "parent read-back"
    )
    metadata: Record = {
        "schema_version": 1,
        "policy": POLICY,
        "candidate": expected,
        "start": start,
        "through": through,
        "effective_from": effective,
        "mapping_hash": resolver.mapping_hash,
        "sessions": bindings,
        "files": {p.name: file_sha256(p) for p in stage.iterdir()},
    }
    version = digest(metadata)
    atomic_write_json(stage / "manifest.json", {**metadata, "digest": version})
    return load_version(stage, version)


def _pointer(settings: AppSettings, expected: str) -> Record:
    root = settings.paths.processed_data / ROOT
    require(not root.is_symlink() and not (root / "versions").is_symlink(), "redirected deployment")
    if root.exists():
        state = document(root / "active.json")
        require(
            state.get("version") == expected and state.get("state") in {"active", "hold"},
            "active version changed",
        )
        return state
    require(
        expected == "none" and active_release(settings.paths.processed_data) is None,
        "expected previous release is missing",
    )
    return {}


def publish_release(
    settings: AppSettings, candidate: Path, expected_digest: str, expected_active: str, today: str
) -> Release:
    """Caller holds the configured exclusive lock. The active pointer is committed last."""
    processed = settings.paths.processed_data
    root = processed / ROOT
    require(re.fullmatch("[a-f0-9]{64}", expected_digest), "invalid candidate digest")
    require(
        candidate.resolve().is_relative_to(settings.paths.reports.resolve()),
        "candidate outside reports",
    )
    prior = _pointer(settings, expected_active)
    with tempfile.TemporaryDirectory(dir=processed, prefix=".adjustment-") as temp:
        bundle = Path(temp) / "deployment"
        versions = bundle / "versions"
        versions.mkdir(parents=True)
        staged = _prepare(versions / "pending", settings, candidate, expected_digest, today)
        version = staged.version
        require(_pointer(settings, expected_active) == prior, "concurrent release change")
        if not prior:
            staged.folder.rename(versions / version)
            # A failure after the directory rename leaves a resumable hold,
            # never an enabled release with missing prerequisites.
            pending = {"version": version, "state": "hold"}
            atomic_write_json(bundle / "active.json", pending)
            require(document(bundle / "active.json") == pending, "pending pointer read-back")
            bundle.rename(root)
        else:
            destination = root / "versions" / version
            if not destination.exists():
                staged.folder.rename(destination)
            load_version(destination, version)
        _switch(processed, version)
    actual = active_release(processed)
    if actual is None or actual.version != version:
        raise RuntimeError("adjustment activation read-back failed")
    return actual


def hold_release(settings: AppSettings, expected_active: str) -> None:
    """Fail closed. Never silently fall back to known-bad raw factors."""
    prior = _pointer(settings, expected_active)
    require(prior, "no version to hold")
    pointer = settings.paths.processed_data / ROOT / "active.json"
    atomic_write_json(pointer, {"state": "hold", "version": expected_active})
    require(document(pointer)["state"] == "hold", "failed to suspend adjustment release")


def _switch(processed: Path, version: str) -> None:
    marker = processed / "_feature_adjustment_required.json"
    require(not marker.is_symlink(), "redirected activation marker")
    if not marker.exists():
        atomic_write_json(marker, {"first_version": version})
    require(
        re.fullmatch("[0-9a-f]{64}", str(document(marker).get("first_version", ""))),
        "invalid activation marker",
    )
    atomic_write_json(processed / ROOT / "active.json", {"version": version, "state": "active"})


def restore_release(settings: AppSettings, expected_active: str, target: str) -> Release:
    """Restore a pinned generation from hold, even after legitimate later appends."""
    prior = _pointer(settings, expected_active)
    require(prior.get("state") == "hold", "suspend the current version before restoration")
    processed = settings.paths.processed_data
    release = load_version(processed / ROOT / "versions" / target, target)
    meta = release.metadata
    previous = read_manifest(processed / "features_daily") or {}
    if previous.get("requested_end_date", "") >= release.effective:
        require(
            (previous.get("feature_adjustment") or {}).get("version") == target,
            "cannot restore across features already built by another generation",
        )
    resolver = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
    require(resolver.mapping_hash == meta["mapping_hash"], "security mapping changed")
    rows, effective, days = _parent(settings, meta["start"], meta["through"], meta["through"])
    require(
        effective == release.effective and session_hashes(rows) == meta["sessions"],
        "release parent changed",
    )
    corrected = repaired_rows(rows, release.patch(), meta["through"])
    verify_probe(settings, corrected, tuple(days[-2:]))
    require(_pointer(settings, expected_active) == prior, "concurrent release change")
    _switch(processed, target)
    require(
        document(processed / ROOT / "active.json") == {"state": "active", "version": target},
        "restore read-back",
    )
    return release
