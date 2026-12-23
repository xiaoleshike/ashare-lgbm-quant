"""Diagnostic-only THS membership captures, outside both canonical dataset trees."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.utils.manifest import atomic_write_json, file_sha256


def _sha(path: Path) -> str:
    digest = file_sha256(path)
    if digest is None:
        raise DataValidationError(f"missing ths_member quarantine file: {path.name}")
    return digest


def quarantine_members(
    root: Path,
    day: str,
    directory: pd.DataFrame,
    members: pd.DataFrame,
    gaps: dict[str, str],
) -> Path:
    """Publish only fully checked boards; gaps and successes must partition the directory."""
    expected = set(directory.ts_code)
    covered = set(members.ts_code)
    if (
        not gaps
        or covered.intersection(gaps)
        or covered.union(gaps) != expected
        or not members.trade_date.astype("string").eq(day).fillna(False).all()
        or members.duplicated(["ts_code", "con_code"]).any()
    ):
        raise DataValidationError("inconsistent ths_member quarantine coverage")

    # Dataset readers recursively scan Parquet beneath the individual dataset directory.
    parent = root
    for segment in ("_quarantine", "ths_member", day):
        parent = parent / segment
        if parent.is_symlink():
            raise DataValidationError("redirected ths_member quarantine directory")
    tables = {
        "directory.parquet": directory.sort_values("ts_code").reset_index(drop=True),
        "members.parquet": members.sort_values(["ts_code", "con_code"]).reset_index(drop=True),
    }
    try:
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix=".stage-") as tmp:
            stage = Path(tmp) / "capture"
            stage.mkdir()
            for name, frame in tables.items():
                frame.to_parquet(stage / name, index=False)
                if not pd.read_parquet(stage / name).equals(frame):
                    raise DataValidationError(f"ths_member quarantine read-back failed: {name}")
            hashes = {name: _sha(stage / name) for name in tables}
            manifest = {
                "contract": "ths_member_quarantine_v1",
                "status": "INCOMPLETE",
                "trade_date": day,
                "expected_boards": len(expected),
                "covered_boards": len(covered),
                "rows": len(members),
                "gaps": gaps,
                "files": hashes,
            }
            marker = stage / "manifest.json"
            atomic_write_json(marker, manifest)
            identity = _sha(marker)
            output = parent / identity
            if not output.exists() and not output.is_symlink():
                if json.loads(marker.read_bytes()) != manifest:
                    raise DataValidationError("ths_member quarantine manifest read-back failed")
                stage.rename(output)
            # A repeat may reuse the exact content, never repair or promote an older capture.
            if (
                output.is_symlink()
                or {p.name for p in output.iterdir()} != {*tables, "manifest.json"}
                or any(p.is_symlink() for p in output.iterdir())
                or file_sha256(output / "manifest.json") != identity
                or any(file_sha256(output / name) != digest for name, digest in hashes.items())
            ):
                raise DataValidationError("damaged ths_member quarantine capture")
            return output
    except OSError as error:
        raise DataValidationError(f"ths_member quarantine I/O failure: {error}") from error
