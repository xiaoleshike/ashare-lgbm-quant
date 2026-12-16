"""Prospective registration. Observed outcomes cannot change the sample or selections."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.models.research_policy import load_research_policy
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.orchestration.lock import configured_production_lock_path, production_lock
from ashare_quant.utils.manifest import atomic_write_json

from . import service
from .api import Payload, protocol, utc_now
from .evidence import Evidence


class Design(BaseModel):
    """Operator-set criteria, frozen before the first signal, never used for stock selection."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
    start: str = Field(pattern="^[0-9]{8}$")
    end: str = Field(pattern="^[0-9]{8}$")
    minimum_pairs: int = Field(ge=1)
    minimum_coverage: float = Field(gt=0, le=1)
    block_sessions: int = Field(ge=5)
    cost_stress_bps: float = Field(ge=0)
    max_drawdown: float = Field(gt=0, le=1)


def _today(instant: datetime) -> str:
    if instant.utcoffset() is None:
        raise DataValidationError("study requires a timezone")
    return instant.astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")


def _sessions(settings: AppSettings, design: Design) -> list[str]:
    start = datetime.strptime(design.start, "%Y%m%d").date()
    end = datetime.strptime(design.end, "%Y%m%d").date()
    if end < start:
        raise DataValidationError("invalid prospective window")
    with production_lock(
        configured_production_lock_path(settings.paths.runs), command="screen registration calendar"
    ):
        frame = ParquetDataStore(settings.paths.parquet_store).read_dataset(
            get_dataset_spec("trade_cal"), design.start, design.end
        )
    if not {"cal_date", "exchange", "is_open"} <= set(frame.columns):
        raise DataValidationError("incomplete SSE calendar")
    dates = {}
    for row in frame.loc[frame["exchange"].eq("SSE")].itertuples():
        day, flag = str(row.cal_date), str(row.is_open)
        if day in dates or flag not in {"0", "1"}:
            raise DataValidationError("ambiguous SSE calendar")
        dates[day] = flag
    expected = [
        (start + timedelta(days=i)).strftime("%Y%m%d") for i in range((end - start).days + 1)
    ]
    if sorted(dates) != expected:
        raise DataValidationError("missing SSE calendar days")
    sessions = [day for day in expected if dates[day] == "1"]
    if len(sessions) < design.minimum_pairs or len(sessions) < design.block_sessions:
        raise DataValidationError("insufficient planned trading sessions")
    return sessions


def _reference(settings: AppSettings, policy_path: Path) -> Payload:
    options = settings.research.screening
    if options.pilot is None:
        raise DataValidationError("SCREEN_PILOT_REQUIRED")
    return {
        "pilot": options.pilot.model_dump(),
        "protocol": protocol(options),
        "policy_hash": load_research_policy(policy_path).policy_hash,
        "estimator": "paired-5-open-h5-session-block-v1",
        "eligibility": "first-timely-ready-full-union",
        "cost_unit": "basis points",
        "primary": "paired net excess (blocked)",
        "diagnostic": "gross excess H5, no conditional card fills",
    }


def _path(settings: AppSettings, identity: str) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", identity):
        raise DataValidationError("invalid study ID")
    path = settings.paths.runs / "ai_screening" / "studies" / f"{identity}.json"
    service._guard_root(path, settings.paths.runs)
    return path


def register(
    settings: AppSettings, design: Design, policy_path: Path, *, now: datetime | None = None
) -> Payload:
    instant = now or utc_now()
    if design.start <= _today(instant):
        raise DataValidationError("cannot backdate registration")
    reference = _reference(settings, policy_path)
    pilot = reference["pilot"]
    prior = service.load_report(
        settings, pilot["as_of"], pilot["run_id"], pilot["screen_id"], now=instant
    )
    batch = Evidence.model_validate(prior["batch"])
    if len(prior["picks"]) != 5 or datetime.fromisoformat(
        prior["completed_at"]
    ) >= datetime.fromisoformat(batch.expires_at):
        raise DataValidationError("SCREEN_PILOT_REQUIRED")
    spec: Payload = {
        "design": design.model_dump(),
        "reference": reference,
        "sessions": _sessions(settings, design),
        "model_id": batch.model_id,
        "feature_hash": batch.feature_hash,
        "horizon": batch.horizon,
    }
    identity = canonical_payload_hash(spec)
    path = _path(settings, identity)
    record = {"study_id": identity, "registered_at": instant.isoformat(), "spec": spec}
    with production_lock(path.with_suffix(".lock"), command="screen register"):
        if not path.exists():
            atomic_write_json(path, record)
        stored = service._read(path)
        if (
            stored["spec"] != spec
            or stored["study_id"] != identity
            or (_today(datetime.fromisoformat(stored["registered_at"])) >= design.start)
        ):
            raise DataValidationError("invalid registration")
    return {
        "study_id": identity,
        "sessions": len(spec["sessions"]),
        "registered_at": stored["registered_at"],
        "status": "REGISTERED",
    }


def _exposures(batch: Evidence, codes: list[str]) -> Payload:
    """Point-in-time descriptors only; missing peer data stays unavailable."""
    rows = [row for cid, row in batch.facts.items() if batch.codes[cid] in codes]
    groups = [r["industry"] for r in rows if "industry" in r]
    output: dict[str, Any] = {
        "industry_max_share": (
            max(groups.count(g) for g in groups) / len(rows)
            if groups and len(groups) == len(rows)
            else None
        )
    }
    for field in ("total_mv", "realized_volatility", "turnover_rate"):
        output[field] = (
            sum(float(r[field]) for r in rows) / len(rows)
            if rows and all(field in r for r in rows)
            else None
        )
    return output


def evaluate(
    settings: AppSettings,
    identity: str,
    as_of: str,
    policy_path: Path,
    *,
    attach: bool = False,
    now: datetime | None = None,
) -> Payload:
    from .paired import summarize
    from .records import read_day

    instant = now or utc_now()
    today = _today(instant)
    plan = service._read(_path(settings, identity))
    spec = plan["spec"]
    design = Design.model_validate(spec["design"])
    if (
        plan["study_id"] != identity
        or canonical_payload_hash(spec) != identity
        or spec["reference"] != _reference(settings, policy_path)
        or _today(datetime.fromisoformat(plan["registered_at"])) >= design.start
    ):
        raise DataValidationError("study protocol changed")
    if (
        as_of not in spec["sessions"]
        or as_of > today
        or spec["sessions"] != _sessions(settings, design)
    ):
        raise DataValidationError("invalid evaluation session or revised calendar")
    if attach:
        from .outcomes import require_evaluation

        require_evaluation(policy_path, design.start, as_of)
    # Resolve the entire denominator and immutable choices before loading any outcome.
    frozen = [read_day(settings, day, instant) for day in spec["sessions"] if day <= as_of]
    rows = []
    for row, batch in frozen:
        if batch is not None and (
            batch.model_id != spec["model_id"]
            or batch.feature_hash != spec["feature_hash"]
            or batch.horizon != spec["horizon"]
        ):
            row["status"] = "MODEL_CHANGED"
        if row["status"] == "READY" and batch is not None:
            row["exposure"] = {
                side: _exposures(batch, row[side]) for side in ("baseline", "selected")
            }
            if not attach:
                row["label_state"] = "NOT_REQUESTED"
            elif batch.exit_session > as_of:
                row["label_state"] = "NOT_MATURE"
            else:
                from .outcomes import load_outcomes

                try:
                    row["outcomes"] = load_outcomes(
                        settings, batch, batch.exit_session, policy_path
                    )
                    row["label_state"] = "ATTACHED"
                except (DataValidationError, OSError, ValueError):
                    # Never guess a later incremental artifact, or switch to a proxy label.
                    row["label_state"] = "OBSERVATION_UNAVAILABLE"
        rows.append(row)
    summary = summarize(
        rows,
        minimum_pairs=design.minimum_pairs,
        minimum_coverage=design.minimum_coverage,
        block_sessions=design.block_sessions,
    )
    return {
        "study_id": identity,
        "as_of": as_of,
        "summary": summary,
        "days": rows,
        "design": design.model_dump(),
        "net_evaluation": "BLOCKED_NO_TOP5_ACCOUNTING",
    }
