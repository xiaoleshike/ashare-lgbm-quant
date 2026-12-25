"""Reconstruct the original, whole prospective Shadow source without running inference."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.backtest.continuous_source import read_json
from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.models.inference import load_registered_feature_list
from ashare_quant.models.registry import ModelRegistry
from ashare_quant.models.shadow.ensemble import build_percentile_ensemble, ensemble_model_id
from ashare_quant.models.shadow.schemas import MODEL_ROLES
from ashare_quant.models.shadow.scoring import add_score_percentile
from ashare_quant.models.shadow.service import PREDICTION_COLUMNS, _rank
from ashare_quant.models.shadow.storage import (
    canonical_payload_hash,
    logical_prediction_hash,
    read_complete_manifest,
)
from ashare_quant.monitoring.performance_observation import timing
from ashare_quant.monitoring.performance_observation.historical_source import _require_contained
from ashare_quant.monitoring.performance_observation.lineage import build_model_lineage
from ashare_quant.monitoring.performance_observation.validation import (
    _validate_shadow_manifest,
    _validate_shadow_rows,
    normalize_shadow_lineage,
)
from ashare_quant.orchestration.lock import production_runs_root
from ashare_quant.orchestration.publication import _find_run_manifest
from ashare_quant.orchestration.session_calendar import calendar_flags

type Record = dict[str, Any]
_HORIZONS = (5, 10, 20, 60)
# Do not inherit eligibility for new production stages or damage to Paper.
_REPORT_CONFLICTS = {
    "model_predict",
    "strategy_candidates",
    "research_report",
    "research_explain",
    "research_decision",
    "production_observation",
}


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise DataValidationError(f"SHADOW_PUBLICATION_{code}")


def _calendar(settings: AppSettings, day: str) -> Record:
    # Only the contiguous segment through T+1 belongs to this source. Future
    # calendar extensions must not change its identity.
    _require(settings.production.timezone == "Asia/Shanghai", "TIMEZONE")
    start = timing._day(day)
    exchange = settings.data.calendar_exchange
    flags = calendar_flags(
        ParquetDataStore(settings.paths.parquet_store),
        exchange,
        day,
        (start + timedelta(days=31)).strftime("%Y%m%d"),
    )
    segment = {}
    for offset in range(32):
        key = (start + timedelta(days=offset)).strftime("%Y%m%d")
        flag = flags.get(key)
        _require(flag is not None and (offset != 0 or flag is True), "CALENDAR_UNVERIFIED")
        segment[key] = flag
        if offset and flag:
            return dict(
                exchange=exchange,
                session_flags=segment,
                entry_date=key,
                deadline=timing._day(key).replace(hour=9, minute=30).isoformat(),
            )
    raise DataValidationError("SHADOW_PUBLICATION_CALENDAR_UNVERIFIED")


def _challengers(settings: AppSettings, m: Record, day: str, fusion: str) -> dict[str, str]:
    # Look up the historical IDs, never today's Champion or configured challenger list.
    registered = ModelRegistry(settings.paths.models).list_models()
    records = {rec.model_id: rec for rec in registered}
    _require(len(records) == len(registered), "AMBIGUOUS_MODELS")
    checks = m["readiness"]["checks"]
    ids = checks["challenger_model_ids"]
    _require(set(ids) == {str(h) for h in _HORIZONS} and len(set(ids.values())) == 4, "CHALLENGERS")
    digests = {}
    for horizon in _HORIZONS:
        model_id = ids[str(horizon)]
        model = records.get(model_id)
        if model is None:
            raise DataValidationError("SHADOW_PUBLICATION_MISSING_MODEL")
        artifact = Path(model.artifact_path)
        _require_contained(artifact, settings.paths.models)
        for name in ("manifest.json", "feature_list.json"):
            _require_contained(artifact / name, settings.paths.models)
        manifest = read_json(artifact / "manifest.json")
        _, feature_hash = load_registered_feature_list(artifact, model)
        _require(
            manifest["artifact_name"] == "lightgbm_ranker_challenger"
            and manifest["horizon"] == horizon
            and manifest.get("access_policy") != "frozen_oos_evaluation"
            and manifest.get("feature_list_hash", feature_hash) == feature_hash
            and model.feature_hash == feature_hash == m["feature_hash"],
            "CHALLENGER_SOURCE",
        )
        digests[model_id] = canonical_payload_hash(manifest)
    # Reconstruct the v1 producer ID from its historical config and manifest pins.
    key = canonical_payload_hash(
        dict(
            production_run_id=m["production_run_id"],
            as_of=day,
            champion_prediction_hash=checks["champion_prediction_logical_hash"],
            challenger_model_ids=sorted(digests),
            component_model_ids=sorted(digests),
            challenger_manifest_hashes=sorted(digests.values()),
            feature_hash=m["feature_hash"],
            universe_hash=m["universe_hash"],
            fusion_method=fusion,
            config_hash=m["config_hash"],
        )
    )
    _require(m["shadow_run_id"] == f"shadow_{day}_{key[:16]}", "RUN_HASH")
    return digests


def _champion(
    root: Path, day: str, stage: Record, checks: Record, champion: pd.DataFrame
) -> Record:
    summary = read_json(root / day / "production_summary.json")
    model = champion.model_id.iloc[0]
    pins = [
        pin
        for path, pin in stage["artifact_hashes"].items()
        if Path(path).absolute() == (root / day / "predictions.parquet").absolute()
    ]
    reference = champion[["trade_date", "ts_code", "prediction_score", "rank"]].sort_values(
        "ts_code"
    )
    logical = canonical_payload_hash(reference.to_dict("records"))
    _require(
        pins == [checks["champion_prediction_hash"]]
        and logical == checks["champion_prediction_logical_hash"]
        and model == summary["model_id"] == stage["metrics"]["model_id"]
        and len(champion)
        == checks["champion_prediction_rows"]
        == stage["metrics"]["prediction_count"],
        "CHAMPION_REFERENCE",
    )
    scores = champion.set_index("ts_code").prediction_score
    candidates = summary["top_candidates"]
    _require(
        len(candidates) == summary["candidate_count"] == len({row["ts_code"] for row in candidates})
        and all(
            row["ts_code"] in scores
            and abs(scores[row["ts_code"]] - row["prediction_score"]) <= 1e-12
            for row in candidates
        ),
        "CHAMPION_SUMMARY",
    )
    return dict(
        model_id=model,
        original_predictions_sha256=pins[0],
        logical_hash=logical,
        candidate_count=len(candidates),
        universe_rows=len(reference),
    )


def _models(settings: AppSettings, day: str, stage: Record, m: Record, df: pd.DataFrame) -> Record:
    _validate_shadow_manifest(m, day)
    _require(tuple(df.columns) == PREDICTION_COLUMNS and len(df) == m["prediction_rows"], "SCHEMA")
    _validate_shadow_rows(df, m, day)
    build_model_lineage(
        normalize_shadow_lineage(df),
        [dict(m, source_signal_date=day, source_key=day)],
        {day: m["parquet_file_sha256"]},
    )
    checks = m["readiness"]["checks"]
    by_role = {model["model_role"]: model for model in m["models"]}
    _require(
        by_role.keys() == MODEL_ROLES
        and len(m["models"]) == len(MODEL_ROLES)
        and bool(df.generated_at.eq(m["generated_at"]).all()),
        "MODEL_INVENTORY",
    )
    groups = {}
    for role, record in by_role.items():
        rows = df[df.model_role == role]
        horizon = (
            None
            if role == "multi_horizon_ensemble"
            else 5
            if role == "champion"
            else int(role.removeprefix("challenger_h"))
        )
        _require(
            not rows.empty
            and rows.model_id.eq(record["model_id"]).all()
            and rows.model_origin.eq(record["model_origin"]).all()
            and record["model_origin"]
            == ("champion" if role == "champion" else "research_challenger")
            and record.get("qualification_only", False) is False
            and not record.get("qualification_run_id")
            and (
                horizon is None
                or (
                    record["source_models"] == []
                    and record["fusion_method"] is None
                    and record.get("source_prediction_hashes", []) == []
                )
            )
            and record["feature_hash"] == m["feature_hash"]
            and record["universe_hash"] == m["universe_hash"]
            and (
                rows.native_horizon.isna().all()
                if horizon is None
                else rows.native_horizon.notna().all() and rows.native_horizon.eq(horizon).all()
            )
            and logical_prediction_hash(rows) == record["prediction_hash"],
            "MODEL_BINDING",
        )
        _require(
            bool(np.isfinite(rows.prediction_score).all())
            and rows.sort_values("rank").ts_code.tolist() == _rank(rows).ts_code.tolist()
            and sorted(rows["rank"]) == list(range(1, len(rows) + 1))
            and rows.score_percentile.equals(add_score_percentile(rows).score_percentile),
            "RANK_OR_PERCENTILE",
        )
        groups[role] = rows
    components = {h: groups[f"challenger_h{h}"] for h in _HORIZONS}
    component_ids = {str(h): by_role[f"challenger_h{h}"]["model_id"] for h in components}
    component_hashes = sorted(by_role[f"challenger_h{h}"]["prediction_hash"] for h in components)
    ensemble = by_role["multi_horizon_ensemble"]
    fusion = ensemble["fusion_method"]
    _require(
        component_ids == checks["challenger_model_ids"]
        and fusion == "percentile_mean"
        and ensemble["source_models"] == sorted(component_ids.values())
        and ensemble["source_prediction_hashes"] == component_hashes
        and ensemble["model_id"]
        == ensemble_model_id(list(component_ids.values()), component_hashes, fusion)
        and build_percentile_ensemble(components).prediction_score.tolist()
        == groups["multi_horizon_ensemble"].sort_values("ts_code").prediction_score.tolist(),
        "ENSEMBLE",
    )
    return dict(
        models=m["models"],
        champion=_champion(settings.paths.reports, day, stage, checks, groups["champion"]),
        challenger_manifest_hashes=_challengers(settings, m, day, fusion),
    )


def reconstruct(settings: AppSettings, incident: Record) -> Record:
    """Require an intact original source. Caller holds the production snapshot lock."""
    root = settings.paths.reports
    runs = production_runs_root(settings.paths.paper_trading)
    day = incident["signal_date"]
    rid = incident["original_production_run_id"]
    folder = root / "shadow_predictions" / day
    _require_contained(folder, root)
    _require(
        bool(incident["affected_components"])
        and set(incident["affected_components"]) <= _REPORT_CONFLICTS,
        "CONFLICT_SCOPE",
    )
    _require(
        "shadow_prediction" in incident["verified_intact_components"]
        and {p.name for p in folder.iterdir()} == {"manifest.json", "predictions.parquet"}
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "BASE_BUNDLE_ONLY",
    )
    m = read_complete_manifest(folder)
    if m is None:
        raise DataValidationError("SHADOW_PUBLICATION_INCOMPLETE")
    run = read_json(_find_run_manifest(runs, rid))
    loop = read_json(root / day / "closed_loop" / rid / "manifest.json")
    stages = {stage["name"]: stage for stage in loop["stages"]}
    shadow = stages["shadow_prediction"]
    run_stages = {item["name"]: item for item in run["stages"]}
    run_shadow = run_stages["shadow_prediction"]["result"]
    checks = m["readiness"]["checks"]
    _require(
        m["production_run_id"] == rid == checks["production_run_id"]
        and m["shadow_run_id"] == loop["shadow_run_id"]
        and shadow["metrics"] == run_shadow["metrics"]
        and shadow["artifact_hashes"] == run_shadow["artifact_hashes"]
        and len(shadow["artifact_hashes"])
        == len(shadow["artifact_paths"])
        == len(run_shadow["artifact_paths"])
        == 2
        and shadow["metrics"]["model_count"] == len(MODEL_ROLES)
        and shadow["metrics"]["prediction_rows"] == m["prediction_rows"]
        and m["config_hash"] == run["config_hash"]
        and m["git_commit"] == run["git_commit"]
        and isinstance(m["git_dirty"], bool)
        and isinstance(run["git_dirty"], bool)
        and checks["universe_hash"] == m["universe_hash"]
        and timing._day(checks["feature_manifest_max_date"]) >= timing._day(day)
        and timing._day(checks["universe_manifest_max_date"]) >= timing._day(day)
        and m["readiness"]["ready"] is True
        and m["readiness"]["hard_failures"] == []
        and checks["production_status"] == "success"
        and checks["production_manifest_exists"] is True
        and checks["access_policy"] == "prospective_production"
        and checks["challenger_artifacts_valid"] is True
        and checks["labels_loaded"] is False
        and checks["historical_evaluation_sources_used"] is False
        and all(
            m["contracts"][key] is False
            for key in (
                "labels_loaded",
                "future_data_loaded",
                "champion_recomputed",
                "registry_modified",
                "candidate_selection_called",
                "paper_trading_called",
                "promotion_called",
            )
        ),
        "SOURCE_CONTRACT",
    )
    binding = {
        k: m[k]
        for k in (
            "production_run_id",
            "shadow_run_id",
            "prediction_hash",
            "feature_hash",
            "universe_hash",
            "parquet_file_sha256",
        )
    }
    proof = timing._proof(root, runs, day, day, binding)
    _require(
        proof.get("run_sha256") == incident["original_run_manifest_sha256"]
        and proof.get("closed_loop_sha256") == incident["original_receipt_sha256"]
        and bool(proof.get("published_at")),
        "UNVERIFIED",
    )
    session = _calendar(settings, day)
    _require(timing._instant(proof["published_at"]) < timing._instant(session["deadline"]), "LATE")
    models = _models(
        settings, day, stages["model_predict"], m, pd.read_parquet(folder / "predictions.parquet")
    )
    return dict(
        signal_date=day,
        original_closed_loop_id=loop["closed_loop_id"],
        original_conflict_preserved=True,
        affected_components=incident["affected_components"],
        timing_contract=timing.CONTRACT,
        timing_status="ON_TIME",
        **session,
        git_dirty=m["git_dirty"] or run["git_dirty"],
        git_commit=m["git_commit"],
        config_hash=m["config_hash"],
        execution_generated_at=m["execution_generated_at"],
        prediction_rows=m["prediction_rows"],
        **{k: v for k, v in proof.items() if k != "models"},
        **models,
    )
