"""Point-in-time use of an explicitly pinned, quote-checked feature adjustment release."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.utils.manifest import file_sha256, read_manifest

KEYS = ["trade_date", "ts_code"]
POLICY = "whole_security_complete_quoted_chain_with_original_breaks_preserve_parent_keys_v1"
ROOT = "feature_adjustments"
type Record = dict[str, Any]


def require(condition: object, reason: str) -> None:
    if not condition:
        raise DataValidationError(f"FEATURE_ADJUSTMENT: {reason}")


def digest(payload: Record) -> str:
    # Lazy import avoids the Shadow service -> production -> features import cycle.
    from ashare_quant.models.shadow.storage import canonical_payload_hash

    return canonical_payload_hash(payload)


def document(path: Path) -> Record:
    require(path.is_file() and not path.is_symlink(), f"missing or redirected {path.name}")
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise DataValidationError(f"unreadable adjustment document {path.name}") from exc
    if not isinstance(payload, dict):
        raise DataValidationError("invalid adjustment document")
    return payload


def authenticated(path: Path, expected: str) -> Record:
    payload = document(path)
    require(payload.pop("digest", None) == expected == digest(payload), "identity mismatch")
    return payload


def validate_files(folder: Path, hashes: Record) -> None:
    require(folder.is_dir() and not folder.is_symlink(), "redirected release")
    for name, expected in hashes.items():
        require(Path(name).name == name and isinstance(expected, str), "invalid child identity")
        path = folder / name
        require(
            not path.is_symlink() and file_sha256(path) == expected,
            f"missing or changed {name}",
        )


@dataclass(frozen=True)
class Release:
    folder: Path
    version: str
    metadata: Record

    @property
    def effective(self) -> str:
        return str(self.metadata["effective_from"])

    def patch(self) -> pd.DataFrame:
        return pd.read_parquet(self.folder / "patch.parquet")


def load_version(folder: Path, version: str) -> Release:
    require(re.fullmatch("[a-f0-9]{64}", version), "invalid version")
    meta = authenticated(folder / "manifest.json", version)
    require(meta.get("schema_version") == 1 and meta.get("policy") == POLICY, "unsupported release")
    require(
        set(meta["files"])
        == {"patch.parquet", "evidence.json", "candidate.json", "parent.parquet"},
        "incomplete release",
    )
    validate_files(folder, meta["files"])
    candidate = authenticated(folder / "candidate.json", meta["candidate"])
    require(
        candidate["policy"] == POLICY
        and candidate["mapping_hash"] == meta["mapping_hash"]
        and candidate["end_date"] == meta["through"]
        and candidate["start_date"] == meta["start"]
        and candidate["files"] == {k: meta["files"][k] for k in ("patch.parquet", "evidence.json")},
        "candidate binding mismatch",
    )
    return Release(folder, version, meta)


def active_release(processed: Path) -> Release | None:
    root = processed / ROOT
    require(not root.is_symlink(), "redirected release root")
    if not root.exists():
        require(
            not (processed / "_feature_adjustment_required.json").exists(),
            "active release disappeared",
        )
        previous = read_manifest(processed / "features_daily") or {}
        require("feature_adjustment" not in previous, "active release disappeared")
        return None
    pointer = document(root / "active.json")
    version = pointer.get("version")
    require(isinstance(version, str) and pointer.get("state") == "active", "release on hold")
    require(not (root / "versions").is_symlink(), "redirected versions")
    return load_version(root / "versions" / str(version), str(version))


def verify_feature_release(processed_root: Path, as_of: str, manifest: Record) -> None:
    """Prevent an older feature matrix from passing the current deployment gate."""
    release = active_release(processed_root)
    provenance = manifest.get("feature_adjustment")
    requested_start = manifest.get("requested_start_date", "")
    if release is None:
        require(provenance is None or as_of < requested_start, "wrong era")
        return
    if as_of < release.effective:
        permit = processed_root / ROOT / "close_permits" / f"{as_of}.json"
        if as_of >= requested_start and (permit.exists() or permit.is_symlink()):
            require(
                isinstance(provenance, dict) and "close_permit" in provenance,
                "missing close provenance",
            )
        if provenance is None or as_of < requested_start:
            return
        # A newly installed version takes effect on the next open. The last
        # completed close may still be covered by the previously published build.
        previous_end = manifest.get("requested_end_date")
        require(
            isinstance(previous_end, str) and as_of <= previous_end <= release.metadata["through"],
            "historical features cross the active release boundary",
        )
        require(isinstance(provenance, dict), "invalid prior feature release provenance")
        version = provenance.get("version")
        require(isinstance(version, str), "invalid prior release identity")
        release = load_version(processed_root / ROOT / "versions" / str(version), str(version))
    if not isinstance(provenance, dict):
        raise DataValidationError("missing feature release provenance")
    proof = dict(provenance)
    if requested_start < release.effective:
        from ashare_quant.features.adjustment_close import read_close_permit

        require(
            "close_permit" in proof
            and proof.get("version") == release.version
            and requested_start == as_of == proof.get("end"),
            "stale or incomplete feature release provenance",
        )
        receipt = read_close_permit(release, requested_start)
        require(
            proof.get("close_permit") == receipt["receipt_sha256"]
            and proof.get("observed") == {as_of: release.metadata["sessions"][as_of]}
            and proof.get("probed") == receipt["proposal"]["anchors"],
            "invalid single-close feature proof",
        )
    else:
        require("close_permit" not in proof, "close permit outside cutoff")
    require(
        proof.pop("digest", None) == digest(proof)
        and proof.get("version") == release.version
        and proof.get("mapping_hash") == release.metadata["mapping_hash"]
        and proof.get("effective_from") == release.effective
        and proof.get("start") == requested_start
        and proof.get("end") == manifest.get("requested_end_date")
        and requested_start <= as_of <= proof.get("end", "")
        and as_of in proof.get("observed", {})
        and as_of in proof.get("probed", []),
        "stale or incomplete feature release provenance",
    )


def calendar_days(calendar: pd.DataFrame, exchange: str, start: str, end: str) -> list[str]:
    require({"exchange", "cal_date", "is_open"} <= set(calendar), "missing calendar columns")
    subset = calendar[calendar.exchange.eq(exchange) & calendar.cal_date.between(start, end)]
    dates = pd.date_range(start, end).strftime("%Y%m%d").tolist()
    require(
        bool(dates)
        and sorted(subset.cal_date) == dates
        and subset.is_open.astype(str).isin(["0", "1", "0.0", "1.0"]).all(),
        "incomplete, duplicate or invalid exchange calendar",
    )
    return sorted(subset.loc[subset.is_open.astype(float).eq(1), "cal_date"])


def source_rows(daily: pd.DataFrame, factors: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    """Keep all factor keys, including unquoted securities, and both original codes."""
    for frame, columns in ((daily, ["close", "pre_close"]), (factors, ["adj_factor"])):
        require(set(KEYS + ["source_ts_code", *columns]) <= set(frame), "missing source fields")
        require(not frame.duplicated(KEYS).any(), "duplicate quote or factor")
        require(set(frame.trade_date) == set(days) and bool(days), "incomplete source sessions")
        require(frame[["ts_code", "source_ts_code"]].notna().all().all(), "missing security code")
        for col in columns:
            values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
            require(np.isfinite(values).all() and (values > 0).all(), f"invalid {col}")
    prices = daily[KEYS + ["close", "pre_close", "source_ts_code"]].rename(
        columns={"source_ts_code": "quote_code"}
    )
    out = factors[KEYS + ["adj_factor", "source_ts_code"]].merge(
        prices, on=KEYS, how="outer", validate="1:1"
    )
    require(out.adj_factor.notna().all(), "quoted security is missing its factor")
    return out.sort_values(KEYS, ignore_index=True)


def session_hashes(rows: pd.DataFrame) -> dict[str, str]:
    """Hash sorted logical rows exactly, allowing unrelated appends to the same partition."""
    results = {}
    for day, group in rows.groupby("trade_date", sort=False):
        h = hashlib.sha256(str(day).encode())
        for name in ("ts_code", "source_ts_code", "quote_code"):
            h.update(json.dumps(group[name].fillna("").tolist(), separators=(",", ":")).encode())
        h.update(group[["adj_factor", "close", "pre_close"]].to_numpy(dtype="<f8").tobytes())
        results[str(day)] = h.hexdigest()
    return results


def breaks(rows: pd.DataFrame) -> pd.DataFrame:
    from ashare_quant.monitoring.performance_observation.adjustment import _broken_links

    quotes = rows.loc[rows.close.notna()].sort_values(["ts_code", "trade_date"])
    return quotes.loc[_broken_links(quotes) & quotes.ts_code.duplicated(), KEYS]


def repaired_rows(rows: pd.DataFrame, patch: pd.DataFrame, through: str) -> pd.DataFrame:
    """Replace complete approved histories only. No level splicing at internal dates."""
    approved = patch[patch.trade_date.isin(rows.trade_date.unique())].sort_values(KEYS)
    selected = rows.trade_date.le(through) & rows.ts_code.isin(patch.ts_code.unique())
    original = rows.loc[selected]
    for before, after in (
        ("trade_date", "trade_date"),
        ("ts_code", "ts_code"),
        ("source_ts_code", "original_source_ts_code"),
        ("adj_factor", "original_factor"),
    ):
        require(
            np.array_equal(original[before].to_numpy(), approved[after].to_numpy()),
            f"parent keys or {before} changed",
        )
    result = rows.copy()
    result.loc[selected, "adj_factor"] = approved.adj_factor.to_numpy()
    result.loc[selected, "source_ts_code"] = approved.source_ts_code.to_numpy()
    bad = breaks(result)
    if not bad.empty:
        raise DataValidationError(
            f"FEATURE_ADJUSTMENT: {len(bad)} broken quote links, first={bad.iloc[0].to_dict()}"
        )
    return result


def verify_probe(settings: AppSettings, rows: pd.DataFrame, dates: tuple[str, ...]) -> None:
    from ashare_quant.features.adjustment_probe import probe_adjustments

    result = probe_adjustments(settings, dates)
    resolver = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
    fresh = resolver.canonicalize_frame(result, "adj_factor").sort_values(KEYS)
    old = rows.loc[rows.trade_date.isin(dates)]
    for name in [*KEYS, "source_ts_code", "adj_factor"]:
        require(
            np.array_equal(old[name].to_numpy(), fresh[name].to_numpy()),
            f"provider restatement or incomplete response at {dates}, field={name}",
        )


def apply_release(
    release: Release,
    settings: AppSettings,
    inputs: dict[str, pd.DataFrame],
    history_start: str,
    start: str,
    end: str,
    *,
    previous: Record | None,
    probe: bool,
) -> Record:
    """Check the full loaded window before any rolling calculation or write."""
    meta = release.metadata
    close_permit = None
    if start < release.effective:
        from ashare_quant.features.adjustment_close import permit_for_build

        require(probe and start == end == meta["through"], "historical start predates release")
        close_permit = permit_for_build(settings, release, start)
    require(history_start >= meta["start"], "history predates verified source coverage")
    resolver = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
    require(resolver.mapping_hash == meta["mapping_hash"], "security mapping changed")
    dates = calendar_days(inputs["trade_cal"], settings.data.calendar_exchange, history_start, end)
    require(start in dates and end in dates, "requested feature dates are not open")
    raw = source_rows(inputs["daily"], inputs["adj_factor"], dates)
    hashes = session_hashes(raw)
    expected = dict(meta["sessions"])
    if previous is not None and previous.get("requested_end_date") == meta["through"]:
        # Verify the boundary even if a prior writer stripped its whole adjustment proof.
        verify_feature_release(settings.paths.processed_data, meta["through"], previous)
    if previous is not None and previous.get("requested_end_date", "") >= release.effective:
        require(
            isinstance(previous.get("feature_adjustment"), dict), "missing prior feature provenance"
        )
        require(
            previous["feature_adjustment"].get("version") == release.version,
            "wrong previous release",
        )
    if previous is not None and "feature_adjustment" in previous:
        require(isinstance(previous["feature_adjustment"], dict), "invalid previous release")
        proof = dict(previous["feature_adjustment"])
        require(proof.pop("digest", None) == digest(proof), "damaged prior feature provenance")
        if proof["version"] == release.version:
            require(
                previous.get("requested_end_date") == proof["end"]
                and proof["end"] in proof["observed"],
                "incomplete prior proof",
            )
            require(end >= proof["end"], "cannot backdate an active feature build")
            expected.update(proof["observed"])
    for day, value in expected.items():
        if history_start <= day <= end:
            require(hashes.get(day) == value, f"restated local quote/factor history on {day}")
    require(
        all(day in expected for day in dates if day <= meta["through"]),
        "unbound historical session",
    )
    result = repaired_rows(raw, release.patch(), meta["through"])
    anchors: tuple[str, ...] = ()
    if probe:
        # Re-read the previous open, release boundary and all dates being published.
        anchors = tuple(
            sorted({*dates[max(0, dates.index(start) - 1) :], meta["through"]} & set(dates))
        )
        verify_probe(settings, result, anchors)
    inputs["adj_factor"] = result[[*KEYS, "adj_factor", "source_ts_code"]]
    identity: Record = {
        "version": release.version,
        "mapping_hash": meta["mapping_hash"],
        "effective_from": release.effective,
        "start": start,
        "end": end,
        "history_start": history_start,
        "observed": {
            day: h
            for day, h in hashes.items()
            if day > meta["through"] or (close_permit and day == start)
        },
        "probed": list(anchors),
        "source_digest": digest(hashes),
    }
    if close_permit is not None:
        require(anchors == tuple(sorted(meta["sessions"])[-2:]), "missing close anchors")
        identity["close_permit"] = close_permit
    identity["digest"] = digest(identity)
    return identity
