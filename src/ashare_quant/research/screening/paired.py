"""Paired H5 list diagnostics over a caller-validated exchange-session spine.

Each input row occupies one expected service session, including missing reports.
Outcomes are matured H5 excess-return fractions supplied by the governed reader.
Neither eligibility nor list turnover depends on outcome availability.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import date
from statistics import fmean
from typing import Any

import numpy as np

from ashare_quant.data.exceptions import DataValidationError

type Row = dict[str, Any]
_DRAWS = 4096


def _check(condition: bool) -> None:
    if not condition:
        raise DataValidationError("invalid paired screening observation or thresholds")


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def _lists(day: Row, previous: str) -> tuple[set[str], set[str], set[str]]:
    key = day["as_of"]
    _check(isinstance(key, str) and len(key) == 8 and key.isdecimal() and key > previous)
    date.fromisoformat(key)
    _check(isinstance(day["status"], str) and bool(day["status"].strip()))
    fee = day["micro_usd"]
    _check(fee is None or (type(fee) is int and fee >= 0))
    for name in ("pool", "baseline", "selected"):
        codes = day[name]
        _check(
            isinstance(codes, list)
            and all(isinstance(c, str) and c and c.strip() == c for c in codes)
            and len(codes) == len(set(codes))
        )
    pool, baseline, selected = set(day["pool"]), set(day["baseline"]), set(day["selected"])
    _check(baseline <= pool and selected <= pool and len(selected) <= 5)
    if day["status"] == "READY":
        _check(len(baseline) == len(selected) == 5)
    else:
        _check(len(baseline) <= 5)
    return pool, baseline, selected


def _labels(pool: set[str], day: Row) -> tuple[dict[str, float], dict[str, str]]:
    outcomes = day["outcomes"]
    _check(isinstance(outcomes, dict) and outcomes.keys() <= pool)
    state = day.get("label_state", "ATTACHED" if outcomes else "NO_OUTCOMES")
    _check(isinstance(state, str) and bool(state.strip()) and (not outcomes or state == "ATTACHED"))
    values: dict[str, float] = {}
    missing: dict[str, str] = {}
    for code in sorted(pool):
        if code not in outcomes:
            missing[code] = "MISSING_OUTCOME" if state == "ATTACHED" else state
            continue
        row = outcomes[code]
        value, reason = row["value"], row["reason"]
        if value is None:
            _check(isinstance(reason, str) and bool(reason.strip()))
            missing[code] = reason
        else:
            _check(type(value) in (int, float) and math.isfinite(value) and reason is None)
            values[code] = float(value)
    return values, missing


def _interval(
    sessions: list[float | None],
    block_sessions: int,
    sufficient: bool,
) -> tuple[int, int, list[float] | None]:
    """Bootstrap fixed contiguous session blocks, appending the tail to the last.

    An empty block still occupies its original span. Resample paired sums and
    counts together, so a missing session is never assigned a return.
    """
    blocks = len(sessions) // block_sessions
    sums, counts = [], []
    for i in range(blocks):
        stop = (i + 1) * block_sessions if i + 1 < blocks else len(sessions)
        valid = [v for v in sessions[i * block_sessions : stop] if v is not None]
        sums.append(math.fsum(valid))
        counts.append(len(valid))
    observed = sum(n > 0 for n in counts)
    if not sufficient or observed < 2:
        return blocks, observed, None
    rng = np.random.default_rng(0)
    distributions = []
    totals, weights = np.array(sums), np.array(counts)
    for _ in range(_DRAWS // 128):
        sample = rng.integers(blocks, size=(128, blocks))
        denominator = weights[sample].sum(axis=1)
        mask = denominator > 0
        distributions.extend((totals[sample].sum(axis=1)[mask] / denominator[mask]).tolist())
    return blocks, observed, [float(v) for v in np.quantile(distributions, (0.025, 0.975))]


def summarize(
    days: list[Row],
    *,
    minimum_pairs: int,
    minimum_coverage: float,
    block_sessions: int,
) -> Row:
    """Summarize the complete chronological service ledger without changing it."""
    _check(
        type(minimum_pairs) is int
        and minimum_pairs > 0
        and type(minimum_coverage) in (float, int)
        and 0 < minimum_coverage <= 1
        and type(block_sessions) is int
        and block_sessions >= 5
    )
    try:
        return _summarize(days, minimum_pairs, minimum_coverage, block_sessions)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise DataValidationError("invalid paired screening ledger") from error


def _summarize(days: list[Row], minimum: int, coverage_floor: float, block: int) -> Row:
    statuses: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    pair_reasons: Counter[str] = Counter()
    history: list[Row] = []
    original_turnover: list[float] = []
    selected_turnover: list[float] = []
    previous: tuple[set[str], set[str]] | None = None
    known_cost = unknown_cost_days = 0
    for day in days:
        pool, baseline, selected = _lists(day, history[-1]["as_of"] if history else "")
        statuses[day["status"]] += 1
        fee = day["micro_usd"]
        if fee is None:
            unknown_cost_days += 1
        else:
            known_cost += fee
        entry: Row = {
            "as_of": day["as_of"],
            "status": day["status"],
            "micro_usd": fee,
            "paired_delta": None,
        }
        history.append(entry)
        if day["status"] != "READY":
            previous = None
            continue
        if previous is not None:
            original_turnover.append(len(baseline - previous[0]) / 5)
            selected_turnover.append(len(selected - previous[1]) / 5)
        previous = baseline, selected
        added, removed = sorted(selected - baseline), sorted(baseline - selected)
        values, missing = _labels(pool, day)
        reasons.update(missing.values())
        union = baseline | selected
        pair_reasons.update(why for code, why in missing.items() if code in union)
        entry.update(
            baseline=list(day["baseline"]),
            selected=list(day["selected"]),
            intersection=sorted(baseline & selected),
            added=added,
            removed=removed,
            pool_size=len(pool),
            missing=missing,
        )
        if not union <= values.keys():
            continue
        original = fmean(values[code] for code in sorted(baseline))
        chosen = fmean(values[code] for code in sorted(selected))
        incoming = [values[code] for code in added]
        outgoing = [values[code] for code in removed]
        # H5 contribution of the changed names to the equally weighted five.
        contribution = (math.fsum(incoming) - math.fsum(outgoing)) / 5
        entry.update(
            baseline_mean=original,
            selected_mean=chosen,
            paired_delta=chosen - original,
            added_mean=_mean(incoming),
            removed_mean=_mean(outgoing),
            change_contribution=contribution,
            pool_mean=None if missing else fmean(values.values()),
        )
    expected = len(days)
    ready = statuses["READY"]
    coverage = ready / expected if expected else None
    paired = [row for row in history if row["paired_delta"] is not None]
    full = [row for row in paired if row["pool_mean"] is not None]
    changed = [row for row in paired if row["added"]]
    sufficient = len(paired) >= minimum and coverage is not None and coverage >= coverage_floor
    blocks, observed, interval = _interval(
        [row["paired_delta"] for row in history], block, sufficient
    )
    return {
        "expected_days": expected,
        "ready_days": ready,
        "coverage": coverage,
        "status_counts": dict(sorted(statuses.items())),
        "known_micro_usd": known_cost,
        "unknown_cost_days": unknown_cost_days,
        "total_micro_usd": None if unknown_cost_days else known_cost,
        "paired_days": len(paired),
        "paired_coverage": len(paired) / expected if expected else None,
        "missing_reasons": dict(sorted(reasons.items())),
        "pair_missing_reasons": dict(sorted(pair_reasons.items())),
        "baseline_mean": _mean([r["baseline_mean"] for r in paired]),
        "selected_mean": _mean([r["selected_mean"] for r in paired]),
        "paired_delta": _mean([r["paired_delta"] for r in paired]),
        "change_contribution": _mean([r["change_contribution"] for r in paired]),
        "changed_days": len(changed),
        "added_mean": _mean([r["added_mean"] for r in changed]),
        "removed_mean": _mean([r["removed_mean"] for r in changed]),
        "pool_days": len(full),
        "pool_mean": _mean([r["pool_mean"] for r in full]),
        "turnover": {
            "basis": "adjacent_ready_one_way_name_fraction",
            "transitions": len(original_turnover),
            "baseline": _mean(original_turnover),
            "selected": _mean(selected_turnover),
        },
        "minimum_pairs": minimum,
        "minimum_coverage": coverage_floor,
        "minimums_met": sufficient,
        "block_sessions": block,
        "blocks": blocks,
        "blocks_with_pairs": observed,
        "paired_delta_ci95": interval,
        "basis": "equal_weight_h5_excess_return_fraction_before_costs",
        "economic_conclusion": "待观察",
        "unavailable_metrics": [
            "fill_rate",
            "delayed_exits",
            "net_returns",
            "cost_stress",
            "drawdown",
            "industry_attribution",
            "style_attribution",
            "operational_card_returns",
        ],
        "daily": history,
    }
