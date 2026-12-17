"""Validate local conditions against a single mixed batch with no future lookups."""

import re

from tests.screening_fixture import seal_sources
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_enrichment import _write_day
from tests.test_screening_evidence import fixture_settings
from tests.test_screening_projection import _inputs

from ashare_quant.research.decision_support import InvestmentDecisionSupport
from ashare_quant.research.screening.conditions import local_conditions
from ashare_quant.research.screening.contract import LABELS, validate_second
from ashare_quant.research.screening.evidence import build_evidence


def test_same_session_distinguishes_recovery_from_reversal_and_unknown(tmp_path):
    batch = build_evidence(fixture_settings(tmp_path, 5), "20240102", "fixture_run")
    first, second = fake_first(batch), fake_second(batch)
    above, below, weak, unknown, equal = batch.baseline
    batch.facts[below].update(
        ma20_ratio=-0.0062,
        watch_at_or_above_ma20="watch",
        realized_volatility=0.08,
        risk_volatility_elevated="triggered",
    )
    batch.facts[weak].update(
        amount_ratio_20d=0.72,
        watch_amount_activity_sufficient="watch",
        turnover_rate=0.01,
        watch_turnover_sufficient="watch",
    )
    for field in ("ma20_ratio", "amount_ratio_20d", "turnover_rate", "realized_volatility"):
        del batch.facts[unknown][field]
        batch.missing[unknown][field] = "not_available"
    for key in ("at_or_above_ma20", "amount_activity_sufficient", "turnover_sufficient"):
        del batch.facts[unknown][f"watch_{key}"]
    batch.facts[equal].update(ma20_ratio=0.0, amount_ratio_20d=1.0)
    for review in first["reviews"]:
        if review["candidate_id"] in (weak, unknown):
            review["supports"][0]["fact_ids"].pop()
    picks = second["picks"]
    picks[3].update(watch_rule_ids=["check_open"], review_rule_ids=["horizon"])
    validate_second(batch, first, second)

    cards = {pick["candidate_id"]: dict(local_conditions(batch, pick)) for pick in picks}
    for cid, card in cards.items():
        assert list(card) == ["次日观察", "放弃条件", "持有与退出"]
        assert LABELS["check_open"] in card["次日观察"]
        assert "不能按开盘价假定成交" in card["次日观察"]
        assert LABELS["untradable"] in card["放弃条件"]
        assert LABELS["adverse_event"] in card["放弃条件"]
        assert batch.exit_session in card["持有与退出"]
        assert LABELS["horizon"] in card["持有与退出"]
        for alias, name in re.findall(r"(c\d+)\.([a-z0-9_]+)", "".join(card.values())):
            assert alias == cid and name in batch.facts[cid]

    assert LABELS["trend_reversal"] in cards[above]["持有与退出"]
    assert "不低于 MA20" in cards[equal]["次日观察"]
    assert "成交额不低于均值" in cards[equal]["次日观察"]
    assert "低于 MA20，偏离 -0.62%" in cards[below]["次日观察"]
    assert "重回均线" in cards[below]["持有与退出"]
    assert LABELS["trend_reversal"] not in cards[below]["持有与退出"]
    assert f"{below}.risk_volatility_elevated" in cards[below]["放弃条件"]
    assert f"{equal}.flag_high_volatility" in cards[equal]["放弃条件"]
    assert "波动偏高" not in cards[above]["放弃条件"]
    assert "成交额低于均值" in cards[weak]["次日观察"]
    assert f"{weak}.watch_turnover_sufficient" in cards[weak]["放弃条件"]
    assert "换手未达标" not in cards[above]["放弃条件"]
    assert cards[unknown]["次日观察"].count("待核实") == 4
    assert "证据不全" in cards[unknown]["持有与退出"]
    assert LABELS["trend_reversal"] not in cards[unknown]["持有与退出"]


def test_only_selected_rules_and_frozen_stock_are_used(tmp_path):
    settings, args = _inputs(tmp_path)
    InvestmentDecisionSupport(**args, freeze_screening=True).generate("20240102")
    seal_sources(tmp_path)
    batch = build_evidence(settings, "20240102", "fixture_run")
    second = fake_second(batch)
    pick = second["picks"][0]
    pick.update(
        watch_rule_ids=["check_open"], cancel_rule_ids=["untradable"], review_rule_ids=["horizon"]
    )
    validate_second(batch, fake_first(batch), second)
    before = dict(local_conditions(batch, pick))
    assert LABELS["adverse_event"] not in before["放弃条件"]
    assert LABELS["trend_reversal"] not in before["持有与退出"]
    assert LABELS["confirm_activity"] not in before["次日观察"]
    _write_day(
        settings.paths.parquet_store,
        "daily",
        [
            dict(ts_code="000001.SZ", trade_date="20240102", close=20.1),
            dict(ts_code="000001.SZ", trade_date=batch.entry, close=10.0),
        ],
    )
    later = build_evidence(settings, batch.as_of, batch.run_id)
    assert dict(local_conditions(later, pick)) == before
    batch.facts[batch.baseline[1]]["ma20_ratio"] = -0.01
    batch.facts[pick["candidate_id"]]["open_gap"] = 0.06
    assert dict(local_conditions(batch, pick)) == before
