"""Small synthetic publication produced without market, account or provider access."""

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd

from ashare_quant.config.settings import DecisionSupportSettings
from ashare_quant.orchestration.closed_loop import (
    closed_loop_stages_from_run,
    publish_closed_loop_manifest,
)
from ashare_quant.research.decision_support import InvestmentDecisionSupport
from ashare_quant.utils.manifest import atomic_write_json


def make_sources(
    tmp_path: Path,
    n: int = 50,
    as_of: str = "20240102",
    run_id: str = "fixture_run",
    *,
    decision_stage: Callable[[], None] | None = None,
) -> None:
    """Publish n candidates, with one higher-scoring security filtered out."""
    root = tmp_path / "reports"
    day = root / as_of
    day.mkdir(parents=True, exist_ok=True)
    run_file = tmp_path / "runs" / as_of / run_id / "manifest.json"
    run_file.parent.mkdir(parents=True, exist_ok=True)
    date = datetime.strptime(as_of, "%Y%m%d").date().isoformat()
    model = "fixture-model"
    config_hash, feature_hash = "a" * 64, "b" * 64
    common = dict(schema_version=1, as_of=as_of, model_id=model)
    rows = [
        dict(
            ts_code=f"{i:06d}.SZ" if i else "600000.SH",
            trade_date=as_of,
            model_id=model,
            prediction_score=1 - i / 100,
        )
        for i in range(n + 1)
    ]
    ranking = [
        dict(ts_code=v["ts_code"], prediction_score=v["prediction_score"], rank=i)
        for i, v in enumerate(rows, 1)
    ]
    selected = [{**v, "rank": i, "selection_reason": "eligible"} for i, v in enumerate(rows[1:], 1)]
    top = [{**v, "rank": i} for i, v in enumerate(ranking[1:], 1)]
    pd.DataFrame(rows).to_parquet(day / "predictions.parquet", index=False)
    pd.DataFrame(ranking).to_csv(day / "ranking.csv", index=False)
    pd.DataFrame(
        selected,
        columns=[
            "rank",
            "ts_code",
            "prediction_score",
            "selection_reason",
            "trade_date",
            "model_id",
        ],
    ).to_csv(day / "candidates.csv", index=False)
    manifest = dict(
        **common,
        artifact_name="production_predictions",
        feature_hash=feature_hash,
        config_hash=config_hash,
        prediction_count=len(rows),
        generation_time=f"{date}T10:01:00+00:00",
        input_artifact_manifests={
            "model": dict(
                experiment_id=model,
                feature_list_hash=feature_hash,
                target="future_excess_ret_5d",
                label_horizon=5,
            )
        },
    )
    atomic_write_json(day / "manifest.json", manifest)
    atomic_write_json(
        day / "candidates_manifest.json",
        dict(
            **common,
            artifact_name="production_candidates",
            feature_hash=feature_hash,
            config_hash=config_hash,
            prediction_manifest=manifest,
            candidate_count=n,
            prediction_count=len(rows),
            generated_time=f"{date}T10:02:00+00:00",
        ),
    )
    generator = InvestmentDecisionSupport(
        raw_root=tmp_path,
        processed_root=tmp_path,
        reports_root=root,
        settings=DecisionSupportSettings(),
    )
    explanations, stocks = [], []
    for rank, candidate in enumerate(selected, 1):
        explanation = dict(
            ts_code=candidate["ts_code"],
            model_rank=rank + 1,
            candidate_rank=rank,
            prediction_score=candidate["prediction_score"],
            confidence="high",
            signal_strength="strong",
            positive_contributions=[
                dict(feature="ret_5d", shap=0.1, value=0.02, description="短期收益")
            ],
            negative_contributions=[
                dict(feature="realized_vol_20d", shap=-0.05, value=0.03, description="波动率")
            ],
        )
        explanations.append(explanation)
        values = pd.Series(
            dict(
                **candidate,
                gap_mean_1d=0.01,
                ma_ratio_20d=0.02,
                amount_ratio_20d=1.6 if rank == 37 else 1.2,
                amihud_20d=0.000001,
                ret_5d=0.02,
                realized_vol_20d=0.03,
                turnover_rate=2.5,
                total_mv=200000.0,
            )
        )
        stocks.append(generator._stock_record(values, explanation))
    for filename, title, values in (
        (
            "decision.json",
            "daily_investment_decision_support",
            dict(stocks=stocks, rules=generator.settings.model_dump(mode="json")),
        ),
        ("explanations.json", "daily_model_explanations", dict(stocks=explanations)),
    ):
        atomic_write_json(
            day / filename,
            dict(
                **common,
                artifact_name=title,
                feature_hash=feature_hash,
                candidate_count=n,
                **values,
            ),
        )
    flags = [dict(ts_code=rows[n]["ts_code"], rank=n, flags=["high_volatility"])] if n else []
    atomic_write_json(
        day / "research_summary.json",
        dict(
            **common,
            artifact_name="daily_quantitative_research_report",
            candidate_count=n,
            prediction_count=len(rows),
            risk_flags=flags,
        ),
    )
    for name in ("daily_report.md", "explanations.md", "decision_report.md"):
        (day / name).write_text("Synthetic report", encoding="utf-8")
    if decision_stage is not None:
        decision_stage()
    observation = root / "production_observation" / f"{as_of}.json"
    atomic_write_json(observation, common)
    atomic_write_json(day / "summary.json", common)
    stages = {
        "model_predict": ["predictions.parquet", "ranking.csv", "manifest.json", "summary.json"],
        "strategy_candidates": ["candidates.csv", "candidates_manifest.json"],
        "research_report": ["research_summary.json", "daily_report.md"],
        "research_explain": ["explanations.json", "explanations.md"],
        "research_decision": ["decision.json", "decision_report.md"],
    }
    artifacts = [str(day / file) for files in stages.values() for file in files]
    atomic_write_json(
        day / "production_summary.json",
        dict(
            **common,
            artifact_name="production_daily_summary",
            run_id=run_id,
            candidate_count=n,
            top_candidates=top,
            artifacts=[*artifacts, str(observation)],
            completed_time=f"{date}T10:03:00+00:00",
            observation_log_path=str(observation),
        ),
    )
    stages.update(publish_production_summary=["production_summary.json"], monitoring=[])
    run_stages = [
        dict(
            name=name,
            status="success",
            result=dict(
                artifact_paths=[str(day / file) for file in files],
                metrics={"component_status": "success"} if name == "monitoring" else {},
            ),
        )
        for name, files in stages.items()
    ]
    run = dict(
        **common,
        run_id=run_id,
        production_run_id=run_id,
        config_hash=config_hash,
        skipped=False,
        pipeline_type="production_daily",
        resolved_as_of=as_of,
        timezone="Asia/Shanghai",
        status="success",
        start_time=f"{date}T10:00:00+00:00",
        end_time=f"{date}T10:05:00+00:00",
        stages=run_stages,
    )
    atomic_write_json(run_file, run)
    seal_sources(tmp_path, as_of, run_id)


def seal_sources(tmp_path: Path, as_of: str = "20240102", run_id: str = "fixture_run") -> None:
    """Model a producer which writes internally inconsistent data before publication."""
    run_file = tmp_path / "runs" / as_of / run_id / "manifest.json"
    run = json.loads(run_file.read_text())
    run["stages"] = [s for s in run["stages"] if s["name"] != "publish_closed_loop_manifest"]
    # Only the temporary fixture may be resealed to isolate semantic validation.
    immutable = tmp_path / "reports" / as_of / "closed_loop" / run_id / "manifest.json"
    immutable.unlink(missing_ok=True)
    path, identity = publish_closed_loop_manifest(
        reports_root=tmp_path / "reports",
        as_of=as_of,
        production_run_id=run_id,
        component_ids={},
        stages=closed_loop_stages_from_run(run_file),
        created_at=run["end_time"],
    )
    run["stages"].append(
        dict(
            name="publish_closed_loop_manifest",
            status="success",
            result=dict(artifact_paths=[str(path)], metrics={"closed_loop_id": identity}),
        )
    )
    atomic_write_json(run_file, run)
