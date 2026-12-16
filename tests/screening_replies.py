"""Deterministic provider fixtures for the synthetic daily release only."""

from typing import Any

from ashare_quant.research.screening.evidence import Evidence


def _ordered(batch: Evidence) -> list[str]:
    by_rank = sorted(batch.facts, key=lambda cid: int(batch.facts[cid]["rank"]))
    # Candidate 37 has materially stronger relative turnover value in the fixture.
    if len(by_rank) >= 37:
        by_rank.insert(4, by_rank.pop(36))
    return by_rank


def fake_first(batch: Evidence) -> dict[str, Any]:
    return {
        "reviews": [
            {
                "candidate_id": cid,
                "review_rank": rank,
                "disposition": "eligible",
                "supports": [{"fact_ids": [f"{cid}.pos1", f"{cid}.amount_ratio_20d"]}],
                "counterevidence": [{"fact_ids": [f"{cid}.neg1"]}],
                "gaps": ["announcements", "financial_statements"],
                "reason_codes": ["support"],
            }
            for rank, cid in enumerate(_ordered(batch), 1)
        ]
    }


def fake_second(batch: Evidence) -> dict[str, Any]:
    order = _ordered(batch)
    alternative = order[5] if len(order) > 5 else None
    picks = []
    for rank, cid in enumerate(order[:5], 1):
        promoted = batch.facts[cid]["rank"] == 37
        ids = [f"{cid}.pos1", f"{cid}.neg1"]
        if alternative is not None:
            why = "stronger_activity" if promoted else "higher_score"
            field = "amount_ratio_20d" if promoted else "score"
            ids += [f"{cid}.{field}", f"{alternative}.{field}"]
        else:
            why = "all_retained"
        picks.append(
            {
                "candidate_id": cid,
                "ai_rank": rank,
                "thesis": "activity" if promoted else "positive_contribution",
                "alternative_id": alternative,
                "why_preferred": why,
                "watch_rule_ids": ["check_open", "confirm_activity"],
                "cancel_rule_ids": ["untradable", "adverse_event"],
                "review_rule_ids": ["horizon", "trend_reversal"],
                "evidence_ids": ids,
            }
        )
    return {"picks": picks, "disputed_ids": []}
