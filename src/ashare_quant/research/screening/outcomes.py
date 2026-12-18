"""Join a frozen candidate list to its original Champion's mature H5 observations."""

from __future__ import annotations

import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.config.settings import AppSettings, DecisionSupportSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.labels.validation import validate_label_frame
from ashare_quant.models.research_policy import enforce_research_window, load_research_policy
from ashare_quant.models.shadow.scoring import load_champion_reference
from ashare_quant.models.shadow.storage import (
    canonical_payload_hash,
    file_sha256,
    read_complete_manifest,
)
from ashare_quant.monitoring.performance.validation import (
    validate_model_lineage,
    validate_observation_frame,
)
from ashare_quant.monitoring.performance_observation.historical_source import (
    _require_contained,
    require_publication_hashes,
)
from ashare_quant.monitoring.performance_observation.maturity import (
    maturity_dates,
    open_sessions,
    require_observation_session,
)
from ashare_quant.monitoring.performance_observation.schemas import OBSERVATION_COLUMNS
from ashare_quant.monitoring.performance_observation.service import _join_labels, _label_hash
from ashare_quant.monitoring.performance_observation.storage import (
    quarantine_legacy_frame,
    read_ordinary_observations,
)
from ashare_quant.monitoring.performance_observation.validation import (
    _validate_shadow_manifest,
    _validate_shadow_rows,
    normalize_shadow_lineage,
)
from ashare_quant.orchestration.lock import production_runs_root

from .evidence import Evidence

type Record = dict[str, Any]


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise DataValidationError(f"screening outcome mismatch: {detail}")


def _date(value: str) -> None:
    try:
        if re.fullmatch("[0-9]{8}", value):
            date.fromisoformat(value)
            return
    except (TypeError, ValueError):
        pass
    raise DataValidationError("invalid screening outcome date")


def require_evaluation(policy_path: Path, start_date: str, end_date: str) -> None:
    """Verify this consumer's explicit grant before any access to outcome artifacts."""
    _date(start_date)
    _date(end_date)
    policy = load_research_policy(policy_path)
    enforce_research_window(
        policy, consumer="gpt_screening_evaluation", start_date=start_date, end_date=end_date
    )


def _champion(root: Path, batch: Evidence) -> tuple[pd.DataFrame, str]:
    # The current Registry can have a different Champion. Use only the exact
    # production and Shadow publications already bound to the frozen evidence.
    day = root / batch.as_of
    sealed = day / "closed_loop" / batch.run_id / "manifest.json"
    for name, path in (
        ("predictions.parquet", day / "predictions.parquet"),
        ("ranking.csv", day / "ranking.csv"),
        ("candidates.csv", day / "candidates.csv"),
        ("immutable_closed_loop_manifest.json", sealed),
    ):
        _require_contained(path, root)
        _require(file_sha256(path) == batch.source_hashes[name], "production source")
    candidates = pd.read_csv(day / "candidates.csv", dtype={"trade_date": str, "model_id": str})
    _require(
        len(candidates) == len(batch.codes) == len(set(batch.codes.values()))
        and set(candidates["ts_code"]) == set(batch.codes.values())
        and set(batch.codes) == set(batch.facts),
        "candidate set",
    )
    ranks = dict(zip(candidates["ts_code"], candidates["rank"], strict=True))
    _require(
        all(batch.facts[cid]["rank"] == ranks[code] for cid, code in batch.codes.items()),
        "candidate rank",
    )
    closed = json.loads(sealed.read_text(encoding="utf-8"))
    stages = [s for s in closed["stages"] if s["name"] == "shadow_prediction"]
    _require(
        closed["as_of"] == batch.as_of
        and closed["production_run_id"] == batch.run_id
        and len(stages) == 1
        and stages[0]["status"] == "success",
        "production run",
    )
    shadow = root / "shadow_predictions" / batch.as_of
    require_publication_hashes(stages[0], directory=shadow, reports_root=root)
    manifest = read_complete_manifest(shadow)
    if manifest is None:
        raise DataValidationError("incomplete screening shadow publication")
    _validate_shadow_manifest(manifest, batch.as_of)
    frame = normalize_shadow_lineage(pd.read_parquet(shadow / "predictions.parquet"))
    _validate_shadow_rows(frame, manifest, batch.as_of)
    champion = frame.loc[frame["model_role"] == "champion"].copy()
    _require(
        manifest["production_run_id"] == batch.run_id
        and manifest["shadow_run_id"] == stages[0]["metrics"]["shadow_run_id"]
        and manifest["feature_hash"] == batch.feature_hash
        and manifest["prediction_rows"] == len(frame)
        and bool(champion["model_id"].eq(batch.model_id).all())
        and bool(champion["model_origin"].eq("champion").all())
        and bool(champion["native_horizon"].eq(5).all())
        and not champion["qualification_only"].any(),
        "shadow identity",
    )
    reference = load_champion_reference(
        predictions_path=day / "predictions.parquet",
        ranking_path=day / "ranking.csv",
        as_of=batch.as_of,
        model_id=batch.model_id,
    )
    _same_rows(champion, reference, list(reference.columns))
    return champion, str(manifest["parquet_file_sha256"])


def _same_rows(actual: pd.DataFrame, expected: pd.DataFrame, columns: list[str]) -> None:
    def ordered(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[:, columns].sort_values("ts_code").reset_index(drop=True)

    try:
        pd.testing.assert_frame_equal(
            ordered(actual), ordered(expected), check_dtype=False, check_exact=True
        )
    except AssertionError:
        raise DataValidationError("screening outcome prediction keys or values differ") from None


def _load(settings: AppSettings, batch: Evidence, cutoff: str) -> dict[str, Record]:
    root = settings.paths.reports
    champion, shadow_hash = _champion(root, batch)
    directory = root / "performance_observation" / cutoff
    for filename in ("observation.parquet", "manifest.json", "metrics.json", "sources"):
        _require_contained(directory / filename, root)
    sources = directory / "sources"
    if sources.is_dir():
        for path in sources.iterdir():
            _require_contained(path, root)
    frame, manifest = read_ordinary_observations(
        directory, settings=settings, runs_root=production_runs_root(settings.paths.paper_trading)
    )
    _require(batch.as_of not in manifest.get("shadow_qualifications", {}), "OBSERVATION_ONLY")
    # V1 lacks frozen source bytes. Do not project v2 to the monitor's v1 schema.
    _require(
        manifest["schema_version"] == 2
        and manifest["access_policy"] == "prospective_production"
        and manifest["observation_as_of"] == manifest["maturity_through"] == cutoff
        and manifest["shadow_prediction_hashes"][batch.as_of] == shadow_hash
        and batch.run_id in manifest["production_run_ids"]
        and batch.model_id in manifest["model_ids"]
        and set(champion["shadow_run_id"]) <= set(manifest["shadow_run_ids"])
        and 5 in manifest["horizons"]
        and manifest["label_generation"]["contract"] == "frozen_keys_cutoff_inputs_v1"
        and manifest["label_generation"]["settings"] == settings.labels.model_dump(mode="json")
        and not settings.labels.delay_unsellable_exit,
        "observation manifest",
    )
    contracts = manifest["contracts"]
    _require(
        contracts["labels_used_only_after_maturity"] is True
        and all(
            contracts[key] is False
            for key in (
                "historical_predictions_used",
                "inference_called",
                "backtest_called",
                "paper_trading_called",
                "registry_modified",
            )
        ),
        "observation isolation",
    )
    validate_observation_frame(frame, cutoff)
    lineage = {m["model_id"]: m for m in manifest["model_lineage"]}
    _require(len(lineage) == len(manifest["model_lineage"]), "duplicate model lineage")
    validate_model_lineage(frame, lineage)
    _require(
        bool(
            (
                frame.signal_date.eq(batch.as_of)
                & frame.model_id.eq(batch.model_id)
                & frame.horizon.eq(5)
            ).any()
        ),
        "Shadow timing",
    )
    _require(bool(frame["observation_as_of"].eq(cutoff).all()), "observation date")
    calendar = ParquetDataStore(settings.paths.parquet_store).read_dataset(
        get_dataset_spec("trade_cal"), end_date=cutoff
    )
    _require(
        canonical_payload_hash(open_sessions(calendar)) == manifest["calendar_hash"], "calendar"
    )
    require_observation_session(open_sessions(calendar.loc[calendar["exchange"] == "SSE"]), cutoff)
    frozen = pd.read_parquet(sources / "trade_cal.parquet")
    sse = frozen.loc[
        frozen["exchange"].eq("SSE") & frozen["cal_date"].between(batch.as_of, batch.exit_session)
    ]
    days = pd.date_range(batch.as_of, batch.exit_session).strftime("%Y%m%d").tolist()
    _require(
        sorted(sse.cal_date) == days
        and bool(sse["is_open"].astype(str).isin(["0", "1"]).all())
        and maturity_dates(open_sessions(sse), batch.as_of, batch.horizon)
        == (batch.entry, batch.exit_session),
        "H5 maturity",
    )
    labels = pd.read_parquet(sources / "labels.parquet")
    _require(
        _label_hash(labels) == manifest["label_hash"]
        and validate_label_frame(
            labels,
            settings.labels.quantile_buckets,
            (5,),
            adjustment_policy=manifest["label_generation"].get("adjustment_policy"),
        ).ok,
        "frozen labels",
    )
    # Replay the production label join on the complete original score universe.
    # Selection of the screened subset happens strictly after that comparison.
    keys = champion.assign(
        horizon=5,
        signal_date=batch.as_of,
        expected_entry_date=batch.entry,
        expected_exit_date=batch.exit_session,
    )
    expected = _join_labels(keys, labels, cutoff)
    quarantine_legacy_frame(directory, expected, manifest)
    actual = frame.loc[frame["signal_date"].eq(batch.as_of) & frame["model_id"].eq(batch.model_id)]
    _same_rows(actual, expected, list(OBSERVATION_COLUMNS))
    by_code = {row["ts_code"]: row for row in actual.to_dict("records")}
    tolerance = DecisionSupportSettings().score_tolerance
    outcomes: dict[str, Record] = {}
    for cid, code in batch.codes.items():
        row = by_code[code]
        _require(
            row["rank"] == batch.facts[cid]["model_rank"]
            and abs(float(row["prediction_score"]) - float(batch.facts[cid]["score"])) < tolerance,
            "candidate prediction",
        )
        reason = row["label_status"]
        value = row["future_excess_ret"]
        if reason == "available":
            _require(math.isfinite(float(value)), "nonfinite return")
            outcomes[code] = {"value": float(value), "reason": None}
        else:
            _require(bool(pd.isna(value)) and bool(str(reason).strip()), "missing label")
            outcomes[code] = {"value": None, "reason": str(reason)}
    return outcomes


def load_outcomes(
    settings: AppSettings, batch: Evidence, observation_as_of: str, policy_path: Path
) -> dict[str, Record]:
    """Read an explicitly selected incremental observation for a validated evidence batch."""
    require_evaluation(policy_path, batch.as_of, observation_as_of)
    _date(batch.entry)
    _date(batch.exit_session)
    _require(
        batch.horizon == 5 and batch.as_of < batch.entry < batch.exit_session <= observation_as_of,
        "immature or unsupported horizon",
    )
    _require(bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", batch.run_id)), "run_id")
    try:
        return _load(settings, batch, observation_as_of)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        raise DataValidationError("invalid screening outcome sources") from exc
