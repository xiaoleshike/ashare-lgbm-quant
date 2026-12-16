"""Synthetic service sessions only, with explicit omissions and H5 overlap."""

from copy import deepcopy

import pytest

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.research.screening.paired import summarize

DATES = (
    "20240102",
    "20240103",
    "20240104",
    "20240105",
    "20240108",
    "20240109",
    "20240110",
    "20240111",
    "20240112",
    "20240115",
)
POOL = [f"{i:06d}.SZ" for i in range(1, 8)]
LIMITS = dict(minimum_pairs=2, minimum_coverage=0.2, block_sessions=5)


def _day(i, status="READY"):
    values = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10, -0.03]
    return dict(
        as_of=DATES[i],
        status=status,
        pool=POOL.copy(),
        baseline=POOL[:5],
        selected=[*POOL[:4], POOL[5]] if status in ("READY", "EXPIRED") else [],
        outcomes={code: dict(value=v, reason=None) for code, v in zip(POOL, values, strict=True)},
        micro_usd=100 if status == "READY" else None,
    )


def test_all_expected_days_keep_failures_and_cost_uncertainty():
    statuses = [
        "READY",
        "EXPIRED",
        "INSUFFICIENT",
        "REFUSED",
        "UNKNOWN",
        "SOURCE_UNAVAILABLE",
        "MISSING",
        "READY",
    ]
    days = [_day(i, state) for i, state in enumerate(statuses)]
    days[1]["micro_usd"] = 5
    original = deepcopy(days)
    result = summarize(days, **LIMITS)
    assert days == original
    assert result["expected_days"] == 8
    assert result["ready_days"] == result["paired_days"] == 2
    assert result["coverage"] == result["paired_coverage"] == 0.25
    assert result["status_counts"] == {s: statuses.count(s) for s in statuses}
    assert result["known_micro_usd"] == 205
    assert result["unknown_cost_days"] == 5 and result["total_micro_usd"] is None
    assert result["turnover"]["transitions"] == 0
    assert result["turnover"]["selected"] is None
    assert result["baseline_mean"] == pytest.approx(0.03)
    assert result["selected_mean"] == pytest.approx(0.04)
    assert result["paired_delta"] == pytest.approx(0.01)
    assert result["pool_mean"] == pytest.approx(0.22 / 7)
    assert result["change_contribution"] == pytest.approx(result["paired_delta"])
    assert result["added_mean"] == pytest.approx(0.10)
    assert result["removed_mean"] == pytest.approx(0.05)
    assert result["daily"][0]["intersection"] == POOL[:4]
    assert result["daily"][0]["added"] == [POOL[5]]
    assert result["daily"][0]["removed"] == [POOL[4]]
    assert result["daily"][1]["paired_delta"] is None
    assert result["economic_conclusion"] == "待观察"
    assert {"fill_rate", "net_returns", "drawdown", "cost_stress"} <= set(
        result["unavailable_metrics"]
    )


def test_partial_labels_do_not_change_lists_or_count_partial_baskets():
    days = [_day(i) for i in range(3)]
    days[1]["selected"] = POOL[:5]
    before = summarize(days, **LIMITS)
    days[0]["outcomes"][POOL[6]] = dict(value=None, reason="SUSPENDED")
    days[1]["outcomes"][POOL[4]] = dict(value=None, reason="NOT_MATURE")
    days[2]["outcomes"].pop(POOL[5])
    after = summarize(days, **LIMITS)
    for old, new in zip(before["daily"], after["daily"], strict=True):
        for key in ("baseline", "selected", "intersection", "added", "removed"):
            assert old[key] == new[key]
    assert before["turnover"] == after["turnover"]
    assert after["turnover"]["transitions"] == 2
    assert after["turnover"]["baseline"] == 0 and after["turnover"]["selected"] == 0.2
    assert after["ready_days"] == 3 and after["paired_days"] == 1
    assert after["paired_delta"] == pytest.approx(0.01)
    assert after["pool_days"] == 0 and after["pool_mean"] is None
    assert after["pair_missing_reasons"] == {"NOT_MATURE": 1, "MISSING_OUTCOME": 1}
    assert after["missing_reasons"] == {**after["pair_missing_reasons"], "SUSPENDED": 1}
    assert after["total_micro_usd"] == 300


def test_no_labels_or_no_service_window_is_not_zero_performance():
    for rows in ([], [{**_day(0), "outcomes": {}}]):
        summary = summarize(rows, **LIMITS)
        assert summary["ready_days"] == len(rows) and summary["paired_days"] == 0
        assert summary["paired_delta"] is None and summary["paired_delta_ci95"] is None
        assert summary["coverage"] == (1.0 if rows else None)
        assert summary["missing_reasons"] == ({"NO_OUTCOMES": 7} if rows else {})
    same = summarize([{**_day(0), "selected": POOL[:5]}], **LIMITS)
    assert same["changed_days"] == 0
    assert same["added_mean"] is None and same["removed_mean"] is None
    assert same["paired_delta"] == same["change_contribution"] == 0


@pytest.mark.parametrize("state", ["NOT_MATURE", "NOT_REQUESTED", "OBSERVATION_UNAVAILABLE"])
def test_preserve_study_attachment_reason_and_reject_early_outcomes(state):
    day = {**_day(0), "label_state": state}
    with pytest.raises(DataValidationError):
        summarize([day], **LIMITS)
    summary = summarize([{**day, "outcomes": {}}], **LIMITS)
    assert summary["ready_days"] == 1 and summary["paired_days"] == 0
    assert summary["missing_reasons"] == {state: 7}


def test_blocks_keep_unserved_sessions_and_coverage_thresholds():
    days = [_day(i, "READY" if i in (0, 9) else "MISSING") for i in range(10)]
    days[9]["outcomes"][POOL[5]]["value"] = 0.0
    result = summarize(days, **LIMITS)
    assert result == summarize(days, **LIMITS)
    assert result["blocks"] == result["blocks_with_pairs"] == 2
    assert result["paired_delta_ci95"] == pytest.approx([-0.01, 0.01])
    assert result["minimums_met"] and result["economic_conclusion"] == "待观察"
    for stricter in ({"minimum_pairs": 3}, {"minimum_coverage": 0.21}):
        gated = summarize(days, **{**LIMITS, **stricter})
        assert not gated["minimums_met"] and gated["paired_delta_ci95"] is None
    days[1], days[9] = _day(1), _day(9, "MISSING")
    one = summarize(days, **LIMITS)
    assert one["blocks_with_pairs"] == 1 and one["paired_delta_ci95"] is None


@pytest.mark.parametrize(
    "patch",
    [
        {"as_of": "20240231"},
        {"pool": POOL + POOL[:1]},
        {"baseline": POOL[:4]},
        {"selected": [*POOL[:4], POOL[2]]},
        {"selected": [*POOL[:4], "missing"]},
        {"outcomes": {POOL[0]: {"value": float("nan"), "reason": None}}},
        {"outcomes": {POOL[0]: {"value": None, "reason": None}}},
        {"outcomes": {POOL[0]: {"value": 0, "reason": "NOT_MATURE"}}},
        {"micro_usd": -1},
        {"micro_usd": True},
    ],
)
def test_invalid_day_cannot_be_dropped_or_reweighted(patch):
    with pytest.raises(DataValidationError):
        summarize([{**_day(0), **patch}], **LIMITS)


def test_date_order_and_h5_overlap_enforced():
    for rows in ([_day(1), _day(0)], [_day(0), _day(0)]):
        with pytest.raises(DataValidationError):
            summarize(rows, **LIMITS)
    with pytest.raises(DataValidationError):
        summarize([_day(0)], **{**LIMITS, "block_sessions": 4})
