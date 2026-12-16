"""Local accounting only. No credentials or network needed."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.research.screening.budget import Budget, estimate
from ashare_quant.research.screening.transport import MODEL, Reply

DAY = datetime(2024, 1, 30, 15, 59, tzinfo=UTC)
BODY = {"max_output_tokens": 200, "input": "示例数据"}


def _reply(**changes):
    return Reply(
        response_id="test", model=MODEL, input_tokens=100, output_tokens=3, data={}
    ).model_copy(update=changes)


def test_estimate_uses_compact_utf8_and_maximum_output():
    encoded = json.dumps(BODY, ensure_ascii=False, separators=(",", ":")).encode()
    assert estimate(BODY) == (len(encoded) + 1024) * 10 + 200 * 40
    exact = {**BODY, "input": ""}
    empty = len(json.dumps(exact, ensure_ascii=False, separators=(",", ":")).encode())
    exact["input"] = "x" * (272000 - 1024 - empty)
    assert estimate(exact) == 272000 * 10 + 200 * 40
    exact["input"] += "x"
    with pytest.raises(DataValidationError, match="SCREEN_CONTEXT_LIMIT"):
        estimate(exact)


@pytest.mark.parametrize(
    "body",
    [{}, {"max_output_tokens": True}, {"max_output_tokens": 0}, {**BODY, "input": float("nan")}],
)
def test_unpriceable_body(body):
    with pytest.raises(DataValidationError):
        estimate(body)


def test_reopen_release_and_settle_preserve_ledger(tmp_path):
    budget = Budget(tmp_path)
    full = budget.reserve("unknown", BODY, DAY)
    budget.reserve("settle", BODY, DAY)
    budget.reserve("release", BODY, DAY)
    paid = budget.settle("settle", _reply(cached_tokens=3, cache_write_tokens=11))
    assert paid == 86 * 8 + 2 + 11 * 10 + 3 * 40
    budget.release("release")
    reopened = Budget(tmp_path)
    totals = reopened.totals(DAY)
    assert totals["daily_micro_usd"] == totals["monthly_micro_usd"] == full + paid
    assert totals["daily_reserved_micro_usd"] == totals["monthly_reserved_micro_usd"] == full
    assert BODY["input"].encode() not in budget.path.read_bytes()
    for key in ("unknown", "settle", "release"):
        with pytest.raises(DataValidationError, match="SCREEN_RESERVATION_CONFLICT"):
            reopened.reserve(key, BODY, DAY)
    for key in ("settle", "release", "absent"):
        with pytest.raises(DataValidationError, match="SCREEN_RESERVATION_CONFLICT"):
            reopened.release(key)
        with pytest.raises(DataValidationError, match="SCREEN_RESERVATION_CONFLICT"):
            reopened.settle(key, _reply())
    assert reopened.totals(DAY) == totals


def test_shanghai_limits_by_request_date_and_late_reconciliation(tmp_path):
    cost = estimate(BODY)
    ledger = Budget(tmp_path, cost / 1e6, (2 * cost - 1) / 1e6)
    ledger.reserve("last", BODY, DAY)
    with pytest.raises(DataValidationError, match="SCREEN_BUDGET_EXCEEDED"):
        ledger.reserve("daily", BODY, DAY)
    midnight = DAY + timedelta(minutes=1)
    assert ledger.totals(midnight)["daily_micro_usd"] == 0
    assert ledger.totals(midnight)["monthly_micro_usd"] == cost
    with pytest.raises(DataValidationError, match="SCREEN_BUDGET_EXCEEDED"):
        ledger.reserve("monthly", BODY, midnight)
    feb = midnight + timedelta(days=1)
    assert ledger.totals(feb)["monthly_micro_usd"] == 0
    ledger.reserve("next_month", BODY, feb)
    actual = ledger.settle("last", _reply())
    assert ledger.totals(midnight)["monthly_micro_usd"] == actual
    assert ledger.totals(feb)["monthly_micro_usd"] == cost
    ledger.reserve("late", BODY, midnight)


@pytest.mark.parametrize("invalid", [-1, float("inf"), float("nan"), False])
def test_no_invalid_caps_or_naive_time(tmp_path, invalid):
    with pytest.raises(DataValidationError):
        Budget(tmp_path, invalid)
    with pytest.raises(DataValidationError):
        Budget(tmp_path).reserve("bad", BODY, DAY.replace(tzinfo=None))


@pytest.mark.parametrize(
    "usage",
    [
        dict(cached_tokens=100, cache_write_tokens=1),
        dict(input_tokens=272001),
        dict(cached_tokens=-1),
        dict(cache_write_tokens=True),
        dict(output_tokens=0),
    ],
)
def test_untrusted_usage_cannot_refund_reservations(tmp_path, usage):
    ledger = Budget(tmp_path)
    amount = ledger.reserve("pending", BODY, DAY)
    with pytest.raises(DataValidationError, match="SCREEN_USAGE_INVALID"):
        ledger.settle("pending", _reply(**usage))
    assert ledger.totals(DAY)["daily_reserved_micro_usd"] == amount


def test_known_overrun_is_charged_and_stops_work(tmp_path):
    ledger = Budget(tmp_path, 0.03)
    ledger.reserve("paid", BODY, DAY)
    with pytest.raises(DataValidationError, match="SCREEN_BUDGET_OVERRUN"):
        ledger.settle("paid", _reply(input_tokens=5000))
    assert Budget(tmp_path).totals(DAY)["daily_micro_usd"] == 5000 * 8 + 3 * 40
    with pytest.raises(DataValidationError, match="SCREEN_BUDGET_EXCEEDED"):
        ledger.reserve("next", BODY, DAY)


@pytest.mark.parametrize("same_id", [True, False])
def test_only_one_caller_can_claim_last_budget(tmp_path, same_id):
    count = 8
    barrier = Barrier(count)

    def reserve(i):
        ledger = Budget(tmp_path, estimate(BODY) / 1e6)
        barrier.wait(timeout=10)
        try:
            ledger.reserve("same" if same_id else str(i), BODY, DAY)
            return "ok"
        except DataValidationError as error:
            return str(error)

    with ThreadPoolExecutor(max_workers=count) as workers:
        results = list(workers.map(reserve, range(count)))
    assert results.count("ok") == 1
    error = "SCREEN_RESERVATION_CONFLICT" if same_id else "SCREEN_BUDGET_EXCEEDED"
    assert results.count(error) == count - 1
    assert Budget(tmp_path).totals(DAY)["daily_micro_usd"] == estimate(BODY)


def test_corrupt_or_redirected_ledger_fails_closed(tmp_path):
    ledger = Budget(tmp_path)
    ledger.path.parent.mkdir()
    ledger.path.write_bytes(b"not a sqlite database")
    with pytest.raises(DataValidationError, match="SCREEN_BUDGET_UNAVAILABLE"):
        ledger.reserve("try", BODY, DAY)
    external = ledger.path.rename(tmp_path / "external")
    ledger.path.symlink_to(external)
    with pytest.raises(DataValidationError, match="SCREEN_BUDGET_UNAVAILABLE"):
        ledger.reserve("try", BODY, DAY)
