"""Check a completed production generation before freezing screening evidence."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

from ashare_quant.config.settings import DecisionSupportSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.orchestration.publication import validate_production_publication
from ashare_quant.research.decision_support import InvestmentDecisionSupport, _technical_state

type Record = dict[str, Any]

_STAGE_FILES = {
    "model_predict": ("manifest.json", "predictions.parquet", "ranking.csv"),
    "strategy_candidates": ("candidates_manifest.json", "candidates.csv"),
    "research_report": ("research_summary.json",),
    "research_explain": ("explanations.json",),
    "research_decision": ("decision.json",),
    "publish_production_summary": ("production_summary.json",),
}
_TECHNICAL_FIELDS = (
    "short_return",
    "ma20_ratio",
    "open_gap",
    "amount_ratio_20d",
    "turnover_rate",
    "realized_volatility",
    "amihud_20d",
    "total_mv",
)


def load_sources(reports_root: Path, runs_root: Path, as_of: str, run_id: str) -> Record:
    """Read one specific successful generation. Caller holds the production lock."""
    try:
        if not re.fullmatch(r"[0-9]{8}", as_of) or not re.fullmatch(r"[\w-][\w.-]*", run_id):
            raise DataValidationError("invalid screening date or production run_id")
        datetime.strptime(as_of, "%Y%m%d")
        return _load(reports_root.resolve(), runs_root.resolve(), as_of, run_id)
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        OverflowError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise DataValidationError("invalid or missing screening source") from exc


def _require(valid: bool, detail: str) -> None:
    if not valid:
        raise DataValidationError(f"screening source mismatch: {detail}")


def _unique(pairs: list[tuple[str, Any]]) -> Record:
    values = dict(pairs)
    _require(len(values) == len(pairs), "duplicate JSON key")
    return values


def _json(raw: bytes) -> Record:
    data = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise DataValidationError("expected screening source object")
    return data


def _index(rows: list[Record], key: str) -> dict[str, Record]:
    _require(isinstance(rows, list), "required record list")
    result: dict[str, Record] = {}
    for row in rows:
        value = row[key]
        _require(isinstance(value, str) and value not in result, f"invalid or duplicate {key}")
        result[value] = row
    return result


def _load(root: Path, runs: Path, as_of: str, run_id: str) -> Record:
    day = root / as_of
    # Run directories use UTC start date, which need not equal the local signal date.
    matches = list(runs.glob(f"[0-9]*/{run_id}/manifest.json"))
    _require(len(matches) == 1, "missing or ambiguous run manifest")
    paths = {name: day / name for names in _STAGE_FILES.values() for name in names}
    paths.update(
        {
            "run_manifest.json": matches[0],
            "closed_loop_manifest.json": day / "closed_loop_manifest.json",
            "immutable_closed_loop_manifest.json": day / "closed_loop" / run_id / "manifest.json",
        }
    )
    for path in paths.values():
        _require(path.resolve(strict=True) == path and path.is_file(), "redirected source")
    raw = {key: path.read_bytes() for key, path in paths.items()}
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in raw.items()}
    summary = _json(raw["production_summary.json"])
    refs = summary["artifacts"]
    _require(isinstance(refs, list), "summary artifacts")
    for ref in [*refs, summary["observation_log_path"]]:
        _require(
            isinstance(ref, str) and Path(ref).resolve().is_relative_to(root), "outside report root"
        )
    _require(
        summary
        == validate_production_publication(
            reports_root=root,
            runs_root=runs,
            as_of=as_of,
            expected_run_id=run_id,
            run_manifest_path=paths["run_manifest.json"],
            require_successful_run=True,
        ),
        "production summary changed",
    )
    run = _json(raw["run_manifest.json"])
    _require(
        run["pipeline_type"] == "production_daily"
        and run["resolved_as_of"] == as_of
        and run["production_run_id"] == run_id
        and run["skipped"] is False
        and "--dry-run" not in str(run.get("command")),
        "production run",
    )
    closed = _json(raw["immutable_closed_loop_manifest.json"])
    _require(closed == _json(raw["closed_loop_manifest.json"]), "closed-loop projection")
    _require(
        _instant(summary["completed_time"])
        <= _instant(closed["created_at"])
        <= _instant(run["end_time"]),
        "closed-loop publication time",
    )
    monitor = _check_closed_loop(closed, run, day, refs, hashes)
    result = _check_content(raw, run, summary, day)
    for name, path in paths.items():
        _require(
            path.resolve(strict=True) == path and file_sha256(path) == hashes[name],
            "changed during capture",
        )
    return {
        **result,
        "as_of": as_of,
        "run_id": run_id,
        "source_hashes": hashes,
        "monitor_status": monitor,
    }


def _check_closed_loop(
    closed: Record, run: Record, day: Path, refs: list[str], hashes: dict[str, str]
) -> str:
    """Bind consumed files to their producing stages without following arbitrary references."""
    stages = _index(run["stages"], "name")
    publication = stages["publish_closed_loop_manifest"]
    digest = canonical_payload_hash(
        {k: v for k, v in closed.items() if k not in {"created_at", "closed_loop_id"}}
    )
    _require(
        closed["artifact_name"] == "production_closed_loop_manifest"
        and closed["schema_version"] == 1
        and closed["manifest_written_last"] is True
        and closed["production_run_id"] == run["run_id"]
        and closed["as_of"] == run["as_of"]
        and publication["status"] == "success"
        and publication["result"]["metrics"]["closed_loop_id"]
        == closed["closed_loop_id"]
        == f"closed_loop_{digest[:24]}",
        "closed-loop identity",
    )
    sealed = _index(closed["stages"], "name")
    for stage, files in _STAGE_FILES.items():
        original, frozen = stages[stage], sealed[stage]
        _require(original["status"] == frozen["status"] == "success", stage)
        for name in files:
            matches = [p for p in frozen["artifact_paths"] if Path(p).absolute() == day / name]
            _require(
                len(matches) == 1
                and matches[0] in original["result"]["artifact_paths"]
                and (name == "production_summary.json" or matches[0] in refs)
                and frozen["artifact_hashes"][matches[0]] == hashes[name],
                f"{name} SHA256 or lineage",
            )
    # The outer stage may succeed with an inner component failure.
    status = sealed.get("monitoring", {}).get("metrics", {}).get("component_status", "unavailable")
    recorded = (
        stages.get("monitoring", {})
        .get("result", {})
        .get("metrics", {})
        .get("component_status", "unavailable")
    )
    _require(isinstance(status, str) and status == recorded, "monitoring status")
    return str(status)


def _instant(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    _require(result.tzinfo is not None, "timestamp lacks timezone")
    return result


def _check_content(raw: dict[str, bytes], run: Record, summary: Record, day: Path) -> Record:
    prediction = _json(raw["manifest.json"])
    manifest = _json(raw["candidates_manifest.json"])
    research = _json(raw["research_summary.json"])
    decision = _json(raw["decision.json"])
    explanation = _json(raw["explanations.json"])
    model_id = run["model_id"]
    feature_hash, config_hash = prediction["feature_hash"], run["config_hash"]
    _require(isinstance(model_id, str) and bool(model_id.strip()), "model_id")
    provenance = run.get("source_provenance", {})
    _require(
        provenance.get("model_id") in (None, model_id)
        and provenance.get("feature_hash") in (None, feature_hash),
        "run source provenance",
    )
    for doc, name in (
        (summary, "production_daily_summary"),
        (prediction, "production_predictions"),
        (manifest, "production_candidates"),
        (research, "daily_quantitative_research_report"),
        (decision, "daily_investment_decision_support"),
        (explanation, "daily_model_explanations"),
    ):
        _require(
            doc["schema_version"] == 1
            and doc["artifact_name"] == name
            and doc["as_of"] == run["as_of"]
            and doc["model_id"] == model_id,
            f"{name} identity",
        )
    model = prediction["input_artifact_manifests"]["model"]
    _require(
        manifest["prediction_manifest"] == prediction and model["experiment_id"] == model_id,
        "prediction manifest",
    )
    _require(
        bool(re.fullmatch("[a-f0-9]{64}", feature_hash))
        and feature_hash
        == decision["feature_hash"]
        == explanation["feature_hash"]
        == manifest["feature_hash"]
        == model["feature_list_hash"],
        "feature hash",
    )
    _require(
        bool(re.fullmatch("[a-f0-9]{64}", config_hash))
        and config_hash == manifest["config_hash"] == prediction["config_hash"],
        "config hash",
    )
    _require(
        type(model["label_horizon"]) is int
        and model["label_horizon"] == 5
        and model["target"] == "future_excess_ret_5d",
        "unsupported prediction target",
    )
    # The summary payload may be prepared before Paper. The run ends later.
    cutoff = _instant(summary["completed_time"])
    published_at = _instant(run["end_time"])
    generated = _instant(prediction["generation_time"]).astimezone(ZoneInfo("Asia/Shanghai"))
    _require(
        generated.strftime("%Y%m%d") == run["as_of"] and generated.hour >= 15,
        "prediction predates signal close",
    )
    _require(
        _instant(run["start_time"])
        <= _instant(prediction["generation_time"])
        <= _instant(manifest["generated_time"])
        <= cutoff
        <= published_at
        and cutoff.astimezone(ZoneInfo(run["timezone"])).strftime("%Y%m%d") == run["as_of"],
        "source availability",
    )
    rules = DecisionSupportSettings.model_validate(decision["rules"], strict=True)
    _require(
        all(
            decision["rules"].get(key) == default
            for key, default in DecisionSupportSettings().model_dump().items()
            if key.endswith("_feature")
        ),
        "unrecognized technical feature window",
    )
    tolerance = min(rules.score_tolerance, DecisionSupportSettings().score_tolerance)
    predictions = (
        pl.read_parquet(raw["predictions.parquet"])
        .sort(["prediction_score", "ts_code"], descending=[True, False])
        .to_dicts()
    )
    ranked = pl.read_csv(raw["ranking.csv"]).to_dicts()
    candidates = pl.read_csv(
        raw["candidates.csv"], schema_overrides={"trade_date": pl.String, "model_id": pl.String}
    ).to_dicts()
    _require(bool(predictions) and len(predictions) == len(ranked), "ranking count")
    for doc in (prediction, manifest, research):
        _require(
            type(doc["prediction_count"]) is int and doc["prediction_count"] == len(predictions),
            "prediction count",
        )
    for doc in (manifest, summary, decision, explanation, research):
        _require(
            type(doc["candidate_count"]) is int and doc["candidate_count"] == len(candidates),
            "candidate count",
        )
    universe: dict[str, Record] = {}
    for i, (row, rank) in enumerate(zip(predictions, ranked, strict=True), 1):
        code = row["ts_code"]
        _require(
            bool(re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", code))
            and code not in universe
            and row["model_id"] == model_id
            and row["trade_date"] == run["as_of"],
            "prediction identity",
        )
        _require(
            rank["ts_code"] == code and type(rank["rank"]) is int and rank["rank"] == i,
            "market rank",
        )
        _scores(tolerance, row, rank)
        universe[code] = {**rank, "parquet_score": row["prediction_score"]}
    stocks, flags = _check_candidates(
        day, candidates, summary, decision, explanation, research, universe, rules, tolerance
    )
    return dict(
        model_id=model_id,
        feature_hash=feature_hash,
        config_hash=config_hash,
        horizon=model["label_horizon"],
        cutoff=cutoff.isoformat(),
        published_at=published_at.isoformat(),
        supplement_digest=decision.get("screening_projection_sha256"),
        local_review=decision.get("screening_local_review"),
        stocks=stocks,
        risk_flags=flags,
    )


def _number(value: object) -> float:
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value):
        raise DataValidationError("invalid numeric evidence")
    return float(value)


def _scores(tolerance: float, *rows: Record) -> None:
    scores = [_number(row["prediction_score"]) for row in rows]
    _require(max(scores) - min(scores) < tolerance, "prediction score")


def _check_candidates(
    day: Path,
    candidates: list[Record],
    summary: Record,
    decision: Record,
    explanation: Record,
    research: Record,
    universe: dict[str, Record],
    rules: DecisionSupportSettings,
    tolerance: float,
) -> tuple[list[Record], dict[str, list[str]]]:
    pool = _index(candidates, "ts_code")
    published = _index(summary["top_candidates"], "ts_code")
    details = _index(decision["stocks"], "ts_code")
    reasons = _index(explanation["stocks"], "ts_code")
    risks = _index(research["risk_flags"], "ts_code")
    _require(
        pool.keys() == published.keys() == details.keys() == reasons.keys()
        and risks.keys() <= pool.keys() <= universe.keys(),
        "candidate keys",
    )
    generator = InvestmentDecisionSupport(
        raw_root=day, processed_root=day, reports_root=day.parent, settings=rules
    )
    previous = 0
    flags: dict[str, list[str]] = {}
    for i, (code, candidate) in enumerate(pool.items(), 1):
        market, top, stock, reason = universe[code], published[code], details[code], reasons[code]
        _require(
            candidate["trade_date"] == summary["as_of"]
            and candidate["model_id"] == summary["model_id"],
            "candidate identity",
        )
        _require(
            market["rank"] > previous
            and all(
                type(obj["model_rank"]) is int and obj["model_rank"] == market["rank"]
                for obj in (stock, reason)
            ),
            "model rank",
        )
        previous = market["rank"]
        ranks = [candidate["rank"], top["rank"], stock["candidate_rank"], reason["candidate_rank"]]
        if code in risks:
            ranks.append(risks[code]["rank"])
            values = risks[code]["flags"]
            _require(
                isinstance(values, list)
                and bool(values)
                and all(isinstance(v, str) for v in values),
                "risk flags",
            )
            flags[code] = values
        _require(all(type(rank) is int and rank == i for rank in ranks), "candidate rank")
        _scores(
            tolerance,
            market,
            {"prediction_score": market["parquet_score"]},
            candidate,
            top,
            stock,
            reason,
        )
        _check_evidence(stock, reason, generator)
    return [details[code] for code in pool], flags


def _check_evidence(stock: Record, reason: Record, generator: InvestmentDecisionSupport) -> None:
    for key in (
        "positive_contributions",
        "negative_contributions",
        "signal_strength",
        "confidence",
    ):
        _require(stock[key] == reason[key], "explanation evidence")
    _require(
        stock["signal_strength"] in ("strong", "moderate", "weak")
        and stock["confidence"] in ("high", "medium", "low", "unavailable"),
        "signal",
    )
    for side in ("positive_contributions", "negative_contributions"):
        _require(isinstance(stock[side], list), "feature contributions")
        for entry in stock[side]:
            _require(isinstance(entry["feature"], str), "feature")
            _number(entry["shap"])
            if entry["value"] is not None:
                _number(entry["value"])
    technical = stock["technical_state"]
    values = {
        key: None if technical[key] is None else _number(technical[key])
        for key in _TECHNICAL_FIELDS
    }
    _require(
        technical == _technical_state(values)
        and stock["watch_entry_conditions"] == generator._watch_conditions(values)
        and stock["risk_observations"] == generator._risk_observations(values),
        "technical evidence",
    )
