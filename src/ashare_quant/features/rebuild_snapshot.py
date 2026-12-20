"""Read-back contract for retrospective feature rebuilds, separate from live manifests."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features.adjustments import KEYS, Record, authenticated, digest
from ashare_quant.features.rebuild import ARCHIVED_FINANCIALS, REGISTERED
from ashare_quant.features.storage import FeatureStore
from ashare_quant.features.validation import FeatureValidator
from ashare_quant.universe.storage import UniverseStore
from ashare_quant.universe.validation import validate_universe_frame
from ashare_quant.utils.manifest import atomic_write_json, file_sha256, parquet_artifact_statistics

_POLICY = "retrospective_market_only_archived_financials_v1"
_LIFECYCLE = ["lifecycle_state", "is_ordinary_suspended", "is_listing_suspended", "is_terminal"]


def _inventory(root: Path, sessions: list[str]) -> dict[str, str]:
    if root.is_symlink() or not sessions or sorted(set(sessions)) != sessions:
        raise DataValidationError("invalid rebuild root or date set")
    for day in sessions:
        if re.fullmatch(r"[0-9]{8}", day) is None:
            raise DataValidationError("invalid rebuild date")
        try:
            datetime.strptime(day, "%Y%m%d")
        except ValueError as exc:
            raise DataValidationError("invalid rebuild date") from exc
    months = {day[:6] for day in sessions}
    expected = {
        f"{dataset}/year={month[:4]}/month={month[4:]}/data.parquet"
        for dataset in ("features_daily", "universe_daily")
        for month in months
    }
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise DataValidationError("redirected rebuild input")
        if path.is_file() and path != root / "manifest.json":
            checksum = file_sha256(path)
            if not checksum:
                raise DataValidationError("missing rebuild file")
            files[path.relative_to(root).as_posix()] = checksum
    if set(files) != expected:
        raise DataValidationError("unexpected rebuild inventory")
    return files


def _inspect(root: Path, sessions: list[str]) -> Record:
    store = FeatureStore(root)
    for part in root.rglob("*.parquet"):
        stats = parquet_artifact_statistics(part.parent)
        prefix = f"year={str(stats.min_date)[:4]}/month={str(stats.min_date)[4:6]}"
        dataset = part.relative_to(root).parts[0]
        columns = set(stats.column_names)
        if (
            (dataset == "features_daily" and columns != {*KEYS, *REGISTERED})
            or not set(KEYS).issubset(columns)
            or stats.partition_count != 1
            or str(stats.max_date)[:6] != str(stats.min_date)[:6]
            or part.parent.relative_to(root / dataset).as_posix() != prefix
        ):
            raise DataValidationError(f"invalid {dataset} partition in rebuild")
        keys = pd.read_parquet(part, columns=KEYS)
        if keys.isna().any().any() or keys.ts_code.astype(str).str.strip().eq("").any():
            raise DataValidationError("null or empty rebuild key")
    validation = FeatureValidator(store).validate()
    if not validation.ok:
        raise DataValidationError(f"invalid rebuild features: {validation.errors}")
    universe = UniverseStore(root).read()
    features = store.read()
    if (
        sorted(features.trade_date.unique()) != sessions
        or features[KEYS].isna().any().any()
        or not features[KEYS].equals(universe[KEYS])
        or universe.in_model_universe.isna().any()
    ):
        raise DataValidationError("rebuild dates or Universe keys differ")
    # Old partitions may predate lifecycle capture. Preserve the actual validation
    # verdict. Never manufacture an ACTIVE state or authorize execution from this root.
    status = validate_universe_frame(universe)
    coverage = universe.reindex(columns=_LIFECYCLE).notna()
    legacy = ~coverage.any(axis=1)
    if (coverage.any(axis=1) != coverage.all(axis=1)).any():
        raise DataValidationError("partial historical lifecycle evidence in rebuild")
    missing = sorted(universe.loc[legacy, "trade_date"].unique())
    if set(missing).intersection(universe.loc[~legacy, "trade_date"]):
        raise DataValidationError("mixed historical lifecycle coverage within one session")
    if legacy.any():
        historic = universe.loc[legacy].drop(columns=_LIFECYCLE, errors="ignore")
        if not validate_universe_frame(historic).ok:
            raise DataValidationError("invalid archived Universe membership in rebuild")
    if not legacy.all() and not validate_universe_frame(universe.loc[~legacy]).ok:
        raise DataValidationError("invalid recorded lifecycle in rebuild")
    return {
        "rows": validation.rows,
        "daily_rows": features.groupby("trade_date").size().to_dict(),
        "daily_model_rows": universe.groupby("trade_date").in_model_universe.sum().to_dict(),
        "universe_errors": list(status.errors),
        "missing_lifecycle_sessions": missing,
        "financial_coverage": features.groupby(features.trade_date.str[:6])[
            list(ARCHIVED_FINANCIALS)
        ]
        .count()
        .to_dict(),
    }


def _check_bindings(bindings: dict[str, str]) -> None:
    if not {
        "source",
        "release",
        "config",
        "inputs",
        "outputs",
        "producer",
    } <= bindings.keys() or any(not re.fullmatch("[a-f0-9]{64}", v) for v in bindings.values()):
        raise DataValidationError("missing or invalid rebuild bindings")


def seal_rebuild(stage: Path, sessions: list[str], bindings: dict[str, str]) -> str:
    """Seal a private stage after comparing its contents with the frozen parents."""
    _check_bindings(bindings)
    if (stage / "manifest.json").exists():
        raise DataValidationError("rebuild is already sealed")
    meta: Record = {
        "policy": _POLICY,
        "sessions": sessions,
        "bindings": bindings,
        "files": _inventory(stage, sessions),
        "checks": _inspect(stage, sessions),
    }
    identity = digest(meta)
    atomic_write_json(stage / "manifest.json", {**meta, "digest": identity})
    load_rebuild(stage, identity, sessions, bindings)
    return identity


def load_rebuild(
    root: Path, identity: str, sessions: list[str], bindings: dict[str, str]
) -> Record:
    """Check pinned inputs, date sets and every child before retrospective scoring."""
    _check_bindings(bindings)
    meta = authenticated(root / "manifest.json", identity)
    if (
        meta.get("policy") != _POLICY
        or meta.get("sessions") != sessions
        or meta.get("bindings") != bindings
        or meta.get("files") != _inventory(root, sessions)
        or meta.get("checks") != _inspect(root, sessions)
    ):
        raise DataValidationError("incompatible or changed retrospective rebuild")
    return meta
