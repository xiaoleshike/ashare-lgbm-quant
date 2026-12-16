"""Round-trip provider response validation against an actual temporary production release."""

from copy import deepcopy
from pathlib import Path

import pytest
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_evidence import fixture_settings

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.research.screening.contract import (
    LABELS,
    instructions,
    schema,
    validate_first,
    validate_second,
)
from ashare_quant.research.screening.evidence import Evidence, build_evidence


def _batch(path: Path, n: int) -> Evidence:
    return build_evidence(fixture_settings(path, n), "20240102", "fixture_run")


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    return _batch(tmp_path_factory.mktemp("screening"), 50)


@pytest.mark.parametrize("stage", [1, 2])
def test_schema_is_closed_and_all_fields_required(stage):
    root = schema(stage)
    assert "信号日" in instructions(stage)
    for obj in [root, *root["$defs"].values()]:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == obj["properties"].keys()
        for key, field in obj["properties"].items():
            if key == "disposition":
                continue
            assert set(field.get("items", field).get("enum", [])) <= LABELS.keys()
    for export in (schema, instructions):
        with pytest.raises(DataValidationError):
            export(3)


@pytest.mark.parametrize("n", [0, 4, 5, 10])
def test_small_batches_and_no_alternative(tmp_path, n):
    b = _batch(tmp_path, n)
    first = fake_first(b)
    second = fake_second(b)
    if n < 5:
        assert validate_first(b, first) == []
        with pytest.raises(DataValidationError, match="insufficient"):
            validate_second(b, first, second)
        return
    assert len(validate_first(b, first)) == n
    validate_second(b, first, second)
    if n == 5:
        assert all(pick["alternative_id"] is None for pick in second["picks"])
        second["picks"][0]["alternative_id"] = b.baseline[2]
        with pytest.raises(DataValidationError, match="retained"):
            validate_second(b, first, second)


def test_fifth_can_replace_a_leader_with_measurable_support(batch):
    first = fake_first(batch)
    first["reviews"].reverse()
    second = fake_second(batch)
    validate_second(batch, first, second)
    fifth = second["picks"][-1]
    assert batch.facts[fifth["candidate_id"]]["rank"] == 37
    assert fifth["alternative_id"] == batch.baseline[-1]
    assert fifth["why_preferred"] == "stronger_activity"
    assert len(validate_first(batch, first)) == 10


def test_union_of_controls_and_eligible_reviews(batch):
    first = fake_first(batch)
    for i, review in enumerate(reversed(first["reviews"]), 1):
        review["review_rank"] = i
    expected = [row["candidate_id"] for row in reversed(first["reviews"][-10:])]
    assert validate_first(batch, first) == expected + batch.baseline
    # The promoted 37th candidate is outside these ten and is not a compulsory control.
    with pytest.raises(DataValidationError, match="ineligible"):
        validate_second(batch, first, fake_second(batch))


def test_valid_shortfall_vs_corrupt_pool(batch):
    first = fake_first(batch)
    for review in first["reviews"][4:]:
        review.update(disposition="exclude", reason_codes=["risk"])
    assert validate_first(batch, first) == []
    first["reviews"].pop()
    with pytest.raises(DataValidationError, match="coverage"):
        validate_first(batch, first)


def test_forced_control_cannot_bypass_hard_gap(batch):
    b = batch.model_copy(deep=True)
    first = fake_first(b)
    row = first["reviews"][0]
    cid = row["candidate_id"]
    del b.facts[cid]["neg1"]
    b.missing[cid]["neg1"] = "not_qualified"
    with pytest.raises(DataValidationError, match="evidence"):
        validate_first(b, first)
    row.update(counterevidence=[], disposition="exclude", reason_codes=["missing"])
    assert cid in validate_first(b, first)
    with pytest.raises(DataValidationError, match="ineligible"):
        validate_second(b, first, fake_second(b))
    row.update(disposition="eligible", reason_codes=["support"])
    with pytest.raises(DataValidationError, match="disposition"):
        validate_first(b, first)


def test_missing_daily_data_disqualifies_even_with_directional_evidence(batch):
    b = batch.model_copy(deep=True)
    b.facts[b.baseline[0]]["flag_missing_daily_data"] = "triggered"
    with pytest.raises(DataValidationError, match="disposition"):
        validate_first(b, fake_first(b))


@pytest.mark.parametrize(
    "change",
    [
        {"candidate_id": "c99"},
        {"candidate_id": "c01;run"},
        {"review_rank": 2},
        {"review_rank": True},
        {"review_rank": "1"},
        {"supports": []},
        {"counterevidence": []},
        {"counterevidence": [{"fact_ids": ["SELF.pos1"]}]},
        {"supports": [{"fact_ids": ["SELF.neg1"]}]},
        {"supports": [{"fact_ids": ["OTHER.pos1"]}]},
        {"supports": [{"fact_ids": ["SELF.pos1", "SELF.pos1"]}]},
        {"supports": [{"fact_ids": ["SELF.unknown"]}]},
        {"supports": [{"fact_ids": ["SELF.rank"]}]},
        {"counterevidence": [{"fact_ids": ["SELF.watch_at_or_above_ma20"]}]},
        {"counterevidence": [{"fact_ids": ["SELF.amount_ratio_20d"]}]},
        {"gaps": ["announcements"]},
        {"gaps": ["announcements", "financial_statements", "score"]},
        {"gaps": ["announcements", "financial_statements", "https://fake.invalid"]},
        {"disposition": "exclude", "reason_codes": ["missing"]},
        {"reason_codes": ["risk"]},
        {"target_price": 15},
    ],
)
def test_reject_unverifiable_reviews(batch, change):
    first = fake_first(batch)
    row = first["reviews"][0]
    change = deepcopy(change)
    for side in ("supports", "counterevidence"):
        for basis in change.get(side, []):
            basis["fact_ids"] = [
                ref.replace("SELF", row["candidate_id"]).replace("OTHER", batch.baseline[1])
                for ref in basis["fact_ids"]
            ]
    row.update(change)
    with pytest.raises(DataValidationError) as failure:
        validate_first(batch, first)
    assert "https://" not in str(failure.value)
    assert failure.value.__context__ is None


def test_duplicate_record_with_equal_total_and_wrong_sign(batch):
    first = fake_first(batch)
    first["reviews"][0] = deepcopy(first["reviews"][1])
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_first(batch, first)
    b = batch.model_copy(deep=True)
    b.facts[b.baseline[0]]["pos1"] = "ret_5d -0.04"
    with pytest.raises(DataValidationError, match="directional"):
        validate_first(b, fake_first(b))


@pytest.mark.parametrize(
    "change",
    [
        {"ai_rank": 1},
        {"ai_rank": False},
        {"candidate_id": "c99"},
        {"alternative_id": None},
        {"why_preferred": "all_retained"},
        {"why_preferred": "lower_volatility"},
        {"watch_rule_ids": ["confirm_activity"]},
        {"cancel_rule_ids": []},
        {"review_rule_ids": ["horizon", "horizon"]},
        {"watch_rule_ids": ["check_open", "buy"]},
        {"thesis": "trend"},
        {"thesis": "保证上涨"},
        {"evidence_ids": []},
        {"target_price": 99},
    ],
)
def test_inadmissible_pick_fails_the_entire_result(batch, change):
    second = fake_second(batch)
    second["picks"][-1].update(change)
    with pytest.raises(DataValidationError):
        validate_second(batch, fake_first(batch), second)


def test_disputed_pool_or_incomplete_generation_must_not_publish(batch):
    first = fake_first(batch)
    second = fake_second(batch)
    second["disputed_ids"] = [first["reviews"][-1]["candidate_id"]]
    with pytest.raises(DataValidationError, match="SCREEN_REVIEW_REQUIRED"):
        validate_second(batch, first, second)
    second["disputed_ids"].clear()
    second["picks"].pop()
    with pytest.raises(DataValidationError, match="invalid final ranks"):
        validate_second(batch, first, second)
    second = fake_second(batch)
    second["picks"][0]["candidate_id"] = second["picks"][1]["candidate_id"]
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_second(batch, first, second)


def test_comparison_rejects_false_claim_unrelated_reference_and_runner_up_substitution(batch):
    first = fake_first(batch)
    second = fake_second(batch)
    pick = second["picks"][-1]
    cid = pick["candidate_id"]
    alt = pick["alternative_id"]
    pick["why_preferred"] = "higher_score"
    pick["evidence_ids"] = [f"{cid}.amount_ratio_20d", f"{cid}.score", f"{alt}.score"]
    with pytest.raises(DataValidationError, match="quantitative"):
        validate_second(batch, first, second)
    pick["why_preferred"] = "support_vs_risk"
    pick["evidence_ids"] = [f"{cid}.amount_ratio_20d", f"{alt}.neg1"]
    validate_second(batch, first, second)
    other = first["reviews"][6]["candidate_id"]
    pick["evidence_ids"].append(f"{other}.neg1")
    with pytest.raises(DataValidationError, match="unrelated"):
        validate_second(batch, first, second)
    pick["evidence_ids"].pop(1)
    pick["alternative_id"] = other
    with pytest.raises(DataValidationError, match="runner-up"):
        validate_second(batch, first, second)
