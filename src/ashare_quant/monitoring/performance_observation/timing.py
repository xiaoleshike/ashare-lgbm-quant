"""Separate prediction availability from both signal date and label availability."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.monitoring.performance_observation.historical_source import (
    _identifier,
    _require_contained,
    require_publication_hashes,
)
from ashare_quant.monitoring.performance_observation.maturity import maturity_dates
from ashare_quant.orchestration.lock import production_runs_root
from ashare_quant.orchestration.publication import _read_json

type Record = dict[str, Any]
CONTRACT = "shadow_timing_v1"
ZONE = ZoneInfo("Asia/Shanghai")
GROUP = [
    "observation_as_of",
    "signal_date",
    "model_id",
    "horizon",
    "model_origin",
    "qualification_run_id",
    "shadow_run_id",
]
STATUSES = ("ON_TIME", "LATE", "UNVERIFIED")


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise DataValidationError(f"SHADOW_TIMING_CONFLICT: {reason}")


def _instant(value: object) -> datetime:
    if not isinstance(value, str):
        raise DataValidationError("SHADOW_TIMING_CONFLICT: invalid timestamp")
    try:
        t = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("SHADOW_TIMING_CONFLICT: invalid timestamp") from exc
    _require(t.tzinfo is not None, "missing timezone")
    return t.astimezone(ZONE)


def _day(value: str) -> datetime:
    try:
        result = datetime.strptime(value, "%Y%m%d").replace(tzinfo=ZONE)
    except ValueError as exc:
        raise DataValidationError("SHADOW_TIMING_CONFLICT: invalid session") from exc
    _require(result.strftime("%Y%m%d") == value, "non-canonical session")
    return result


def _production_receipt(
    reports: Path, runs: Path, folder: Path, shadow: Record, evidence: Record
) -> datetime | None:
    run_id = _identifier(shadow["production_run_id"], "production run")
    paths = list(runs.glob(f"[0-9]*/{run_id}/manifest.json"))
    if not paths:
        return None
    _require(len(paths) == 1, "ambiguous production run")
    path = paths[0]
    _require_contained(path, runs)
    run = _read_json(path, "Shadow production run")
    evidence["run_sha256"] = file_sha256(path)
    _require(
        run.get("pipeline_type") == "production_daily"
        and run.get("schema_version") == 1
        and run.get("run_id") == run_id
        and run.get("production_run_id") in (None, run_id)
        and run.get("as_of") == run.get("resolved_as_of", folder.name) == folder.name
        and run.get("status") == "success",
        "production identity or status",
    )
    stages = [s for s in run.get("stages", []) if s.get("name") == "shadow_prediction"]
    if not stages or not run.get("production_run_id"):
        return None
    _require(len(stages) == 1, "duplicate shadow stage")
    stage = stages[0]
    result = stage.get("result", {})
    metrics = result.get("metrics", {})
    _require(
        stage.get("status") == result.get("status") == "success"
        and result.get("name") == "shadow_prediction"
        and run.get("shadow_run_id") == metrics.get("shadow_run_id") == shadow["shadow_run_id"]
        and metrics.get("prediction_rows") == shadow["prediction_rows"],
        "Shadow stage identity",
    )
    require_publication_hashes(result, directory=folder, reports_root=reports)
    if not all(
        (run.get("start_time"), stage.get("start_time"), stage.get("end_time"), run.get("end_time"))
    ):
        return None
    start = _instant(stage["start_time"])
    end = _instant(stage["end_time"])
    _require(
        _instant(run["start_time"]) <= start <= end <= _instant(run["end_time"]), "stage chronology"
    )
    if shadow.get("execution_generated_at"):
        _require(
            _instant(shadow["execution_generated_at"]) >= start, "Shadow generation precedes stage"
        )
    # A later rerun can replace the day's summary. Never use it as a time witness.
    closed = reports / folder.name / "closed_loop" / run_id / "manifest.json"
    if closed.is_file():
        _require_contained(closed, reports)
        loop = _read_json(closed, "closed loop")
        bound = [s for s in loop["stages"] if s.get("name") == "shadow_prediction"]
        _require(
            loop.get("as_of") == folder.name
            and loop.get("production_run_id") == run_id
            and len(bound) == 1
            and bound[0].get("status") == "success"
            and bound[0]["metrics"]["shadow_run_id"] == shadow["shadow_run_id"]
            and end <= _instant(loop["created_at"]),
            "closed-loop receipt",
        )
        require_publication_hashes(bound[0], directory=folder, reports_root=reports)
        evidence["closed_loop_sha256"] = file_sha256(closed)
    return end


def _proof(reports: Path, runs: Path, day: str, source: str, binding: Record) -> Record:
    folder = reports / "shadow_predictions" / day
    sidecar = source != day
    if sidecar:
        folder = folder.joinpath(*source.split(":")[1:])
    _require_contained(folder, reports)
    proof: Record = dict(source_key=source, **binding)
    path = folder / "manifest.json"
    _require_contained(path, reports)
    _require_contained(folder / "predictions.parquet", reports)
    if not path.is_file():
        return proof
    shadow = _read_json(path, "Shadow timing")
    proof["manifest_sha256"] = file_sha256(path)
    _require(
        shadow.get("artifact_name") == "shadow_prediction_bundle"
        and shadow.get("schema_version") == 1
        and all(shadow.get(k) == v for k, v in binding.items())
        and shadow.get("parquet_file_sha256") == file_sha256(folder / "predictions.parquet"),
        "previously observed shadow source changed",
    )
    published: datetime | None
    proof["models"] = sorted(m["model_id"] for m in shadow["models"])
    if sidecar:
        # A sidecar may be published much later than its base production bundle.
        sid = _identifier(shadow["shadow_run_id"], "sidecar run")
        receipt = reports / "shadow_publications" / day / f"{sid}.json"
        if not receipt.is_file():
            return proof
        expected_model = source.split(":")[-1]
        qualification = source.split(":")[1] == "qualification"
        _require(
            shadow.get("model_id") == expected_model
            and proof["models"] == [expected_model]
            and shadow.get("model_origin") == "retrained_challenger"
            and shadow.get("qualification_only") is qualification
            and (shadow.get("qualification_run_id") or "")
            == (source.split(":")[2] if qualification else ""),
            "sidecar lineage",
        )
        _require_contained(receipt, reports)
        doc = _read_json(receipt, "Shadow sidecar receipt")
        _require(
            doc.get("contract") == "sidecar_publication_v1"
            and doc.get("as_of") == day
            and doc.get("shadow_run_id") == sid
            and doc.get("manifest_sha256") == proof["manifest_sha256"]
            and doc.get("parquet_file_sha256") == binding["parquet_file_sha256"],
            "sidecar receipt",
        )
        published = _instant(doc.get("published_at"))
        proof["receipt_sha256"] = file_sha256(receipt)
    else:
        published = _production_receipt(reports, runs, folder, shadow, proof)
    if not shadow.get("execution_generated_at") or published is None:
        return proof
    generated = _instant(shadow["execution_generated_at"])
    _require(_day(day) <= generated <= published, "generation chronology")
    proof["published_at"] = published.isoformat()
    return proof


def _summarize(records: list[Record]) -> Record:
    counts = {s: sum(rec["rows"] for rec in records if rec["status"] == s) for s in STATUSES}
    available = {
        s: sum(rec["available"] for rec in records if rec["status"] == s) for s in STATUSES
    }
    content = dict(contract=CONTRACT, counts=counts, available=available, records=records)
    return {**content, "timing_hash": canonical_payload_hash(content)}


def verified_sessions(summary: object, as_of: str) -> dict[tuple[str, int], dict[str, int]]:
    """Replay the sealed time classification for summary-only governance readers."""
    if not isinstance(summary, dict) or summary.get("contract") != CONTRACT:
        raise DataValidationError("SHADOW_TIMING_CONFLICT: missing timing contract")
    sessions: dict[tuple[str, int], dict[str, int]] = {}
    try:
        records = summary["records"]
        _require(
            isinstance(records, list) and _summarize(records) == summary, "timing summary hash"
        )
        seen = set()
        for rec in records:
            model = (rec["model_id"], rec["horizon"])
            day = rec["signal_date"]
            entry = rec["entry_date"]
            _require((model, day) not in seen, "duplicate signal in timing summary")
            seen.add((model, day))
            _require(
                day < entry <= rec["observation_as_of"] <= as_of
                and type(rec["available"]) is int
                and type(rec["rows"]) is int
                and 0 <= rec["available"] <= rec["rows"],
                "session bounds",
            )
            proof = rec["source"]
            deadline = _day(entry).replace(hour=9, minute=30)
            _require(deadline.isoformat() == rec["deadline"], "entry deadline")
            if rec["status"] == "UNVERIFIED":
                continue
            published = _instant(proof["published_at"])
            _require(
                proof["shadow_run_id"] == rec["shadow_run_id"]
                and proof["source_key"].split(":")[0] == day
                and all(
                    len(value) == 64 and int(value, 16) >= 0
                    for value in (
                        proof["manifest_sha256"],
                        proof["parquet_file_sha256"],
                        proof["run_sha256"]
                        if proof["source_key"] == day
                        else proof["receipt_sha256"],
                    )
                ),
                "publication evidence",
            )
            _require(
                _day(day) <= published
                and rec["status"] == ("ON_TIME" if published < deadline else "LATE"),
                "invalid timing classification",
            )
            if rec["status"] == "ON_TIME":
                days = sessions.setdefault(model, {})
                if rec["available"]:
                    days[day] = rec["available"]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DataValidationError("SHADOW_TIMING_CONFLICT: malformed timing summary") from exc
    return sessions


class TimingLedger:
    """Audit one population per model/signal/horizon, never individual outcomes."""

    def __init__(self, reports: Path, runs: Path | None = None) -> None:
        self.reports = reports
        self.runs = runs if runs is not None else production_runs_root(reports)
        self.records: list[Record] = []
        self._proofs: dict[str, Record] = {}

    def audit(
        self, frame: pd.DataFrame, manifest: Record, *, complete_history: bool = False
    ) -> Record:
        records = []
        sessions = tuple(manifest.get("timing_sessions", ()))
        if sessions:
            _require(
                manifest["schema_version"] == 1
                and sessions == tuple(sorted(set(sessions)))
                and canonical_payload_hash(sessions) == manifest.get("calendar_hash"),
                "calendar identity",
            )
        for key, rows in frame.groupby(GROUP, sort=True):
            row = rows.iloc[0]
            day = str(row.signal_date)
            _day(day)
            model = _identifier(row.model_id, "model")
            source = day
            if row.model_origin == "retrained_challenger":
                if row.qualification_only:
                    qid = _identifier(row.qualification_run_id, "qualification")
                    source = f"{day}:qualification:{qid}:{model}"
                else:
                    source = f"{day}:retrained:{model}"
            fields = [
                "entry_date",
                "exit_date",
                "model_origin",
                "qualification_only",
                "qualification_run_id",
                "production_run_id",
                "shadow_run_id",
                "prediction_hash",
                "feature_hash",
                "universe_hash",
            ]
            _require(
                bool(rows[fields].nunique(dropna=False).eq(1).all()), "mixed identity for signal"
            )
            entry = str(row.entry_date)
            deadline = _day(entry).replace(hour=9, minute=30)
            if sessions:
                _require(
                    maturity_dates(sessions, day, int(row.horizon)) == (entry, row.exit_date),
                    "session mismatch",
                )
            binding = {k: row[k] for k in fields[-5:]}
            digest = manifest.get("shadow_prediction_hashes", {}).get(source)
            binding["parquet_file_sha256"] = digest
            proof: Record = {"source_key": source, **binding}
            if digest and (manifest["schema_version"] == 2 or sessions):
                _require(day < entry, "entry not after signal")
                if source not in self._proofs:
                    self._proofs[source] = _proof(self.reports, self.runs, day, source, binding)
                proof = self._proofs[source]
                _require(
                    all(proof.get(k) == v for k, v in binding.items()),
                    "changed source within history",
                )
                if "models" in proof:
                    _require(model in proof["models"], "model absent from Shadow")
            status = "UNVERIFIED"
            if proof.get("published_at"):
                status = "ON_TIME" if _instant(proof["published_at"]) < deadline else "LATE"
            records.append(
                {
                    **dict(zip(GROUP, key, strict=True)),
                    "entry_date": entry,
                    "deadline": deadline.isoformat(),
                    "status": status,
                    "source": proof,
                    "rows": len(rows),
                    "available": int(rows.label_status.eq("available").sum()),
                }
            )
        result = _summarize(records)
        _require(sum(result["counts"].values()) == len(frame), "incomplete population")
        if "shadow_timing" in manifest:
            _require(
                result == manifest["shadow_timing"],
                "frozen timing differs from publication evidence",
            )
        self.records.extend(records)
        # Even an empty batch pins the earlier, pre-contract projection. Readers
        # of a single batch cannot reconstruct the cumulative prefix.
        if complete_history and "shadow_timing" in manifest:
            _require(
                manifest["metrics_summary"]["timing_hash"] == self.summary()["timing_hash"],
                "cumulative timing differs from frozen observation history",
            )
        return result

    def summary(self) -> Record:
        return _summarize(self.records)

    def eligible(self, frame: pd.DataFrame) -> pd.DataFrame:
        keys = [tuple(rec[k] for k in GROUP) for rec in self.records if rec["status"] == "ON_TIME"]
        if not keys:
            return frame.iloc[:0].copy()
        return frame.loc[pd.MultiIndex.from_frame(frame[GROUP]).isin(keys)].copy()
