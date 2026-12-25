"""Deterministic human-readable monitoring report rendering."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ashare_quant.monitoring.schemas import HealthMetrics

type DataFrame = pd.DataFrame


def build_monitor_summary(
    health: HealthMetrics,
    performance: dict[str, Any],
    portfolios: DataFrame,
    alerts: dict[str, Any],
) -> dict[str, Any]:
    """Build the compact machine-readable monitoring summary."""

    return {
        "schema_version": 1,
        "artifact_name": "production_monitor_summary",
        "as_of": health.as_of,
        "model_id": health.model_id,
        "health": health.to_dict(),
        "performance": performance,
        "portfolio_count": len(portfolios),
        "portfolios": portfolios.to_dict("records"),
        "alerts": alerts,
        "scope": {
            "labels_read": False,
            "model_rescored": False,
            "trading_state_modified": False,
            "orders_generated": False,
        },
    }


def render_monitor_report(summary: dict[str, Any]) -> str:
    """Render stable Markdown without changing source artifacts."""

    health = summary["health"]
    lines = [
        "# Production Model Monitor",
        "",
        "## Health",
        "",
        f"- Date: {summary['as_of']}",
        f"- Model: {summary['model_id']}",
        f"- Universe: {health['universe_size']}",
        f"- Model universe: {health['model_universe_size']}",
        f"- Predictions: {health['prediction_count']}",
        f"- Candidates: {health['candidate_count']}",
        f"- Feature coverage: {health['feature_coverage']:.4f}",
        f"- Score mean/std: {health['score_mean']:.6f} / {health['score_std']:.6f}",
        f"- Score P90-P10 spread: {health['score_spread']:.6f}",
        f"- Duplicate score ratio: {health['duplicate_score_ratio']:.4f}",
        "",
        "## Paper Portfolios",
        "",
        "| Portfolio | NAV | Daily Return | Drawdown | Turnover | Positions | Cash Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["portfolios"]:
        lines.append(
            f"| {row['portfolio_id']} | {row['nav']:.6f} | "
            f"{row['daily_return']:.6f} | {row['drawdown']:.6f} | "
            f"{row['turnover']:.6f} | {row['position_count']} | "
            f"{row['cash_ratio']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Prospective Performance",
            "",
            f"- Model-horizon groups: {len(summary['performance']['models'])}",
            f"- Warnings: {len(summary['performance']['warnings'])}",
            "",
            "## Alerts",
            "",
            f"- Lifecycle events: {len(summary['alerts']['alerts'])}",
            f"- Warnings: {len(summary['alerts']['warnings'])}",
            "",
            "## Scope",
            "",
            "This report is read-only. It does not load labels, rescore the model, "
            "generate orders, or modify paper-trading state.",
            "",
        ]
    )
    if context := summary.get("drift_context"):
        lines.extend(
            [
                "## Historical drift context (diagnostic only)",
                "",
                f"- Status: {context['status']}; sealed history: "
                f"{len(context['history'])}/{context['required_sessions']}",
                f"- Excluded sessions: {len(context['excluded'])}",
                "- Alerts still use the fixed deployment reference.",
            ]
        )
        for row in context.get("features", []):
            lines.append(
                f"- {row['feature']}: {row['interpretation']} "
                f"(fixed: {', '.join(row['fixed_levels'])}; rolling: {row['rolling_level']})"
            )
        for row in context.get("rank_diagnostics", []):
            lines.append(
                f"- {row['feature']}: tie structure only ({row['status']}); "
                "do not infer a change in underlying returns from binned PSI."
            )
            if "fixed_distance" in row:
                lines.append(
                    f"  Distinct ranks: {row['current']['distinct']}; "
                    f"largest group: {row['current']['largest_group_share']:.2%}; "
                    f"fixed distance: {row['fixed_distance']:.5f}."
                )
            if row["status"] == "READY":
                lines.append(
                    f"  Median distance to past sessions: {row['median_distance_to_history']:.5f}; "
                    f"historical pair median: {row['median_prior_pair_distance']:.5f}."
                )
    return "\n".join(lines)
