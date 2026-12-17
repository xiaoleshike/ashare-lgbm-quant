"""Local operating notes for an active, validated selection, using only its frozen facts."""

from __future__ import annotations

from typing import Any

from .contract import LABELS
from .evidence import Evidence, _finite


def local_conditions(batch: Evidence, pick: dict[str, Any]) -> list[tuple[str, str]]:
    """Explain the selected rules without converting next-session observations into fills."""
    cid = pick["candidate_id"]
    facts = batch.facts[cid]
    trend = _finite(facts.get("ma20_ratio"))
    amount = _finite(facts.get("amount_ratio_20d"))
    turnover = facts.get("watch_turnover_sufficient")
    volatility = _finite(facts.get("realized_volatility"))
    watch = [LABELS["check_open"]]
    cancel = [LABELS["untradable"]]
    review = [f"{batch.exit_session} {LABELS['horizon']}"]

    if trend is None:
        watch.append("信号日 MA20 位置待核实")
    else:
        side = "低于" if trend < 0 else "不低于"
        watch.append(f"信号日收盘{side} MA20，偏离 {trend * 100:+.5g}%（{cid}.ma20_ratio）")
    if amount is None:
        watch.append("信号日成交额与二十日均值的比值待核实")
    else:
        watch.append(f"信号日成交额为二十日均值的 {amount:.6g} 倍（{cid}.amount_ratio_20d）")
    if "confirm_activity" in pick["watch_rule_ids"] and amount is not None:
        if amount < 1:
            watch.append("成交额低于均值，留意成交能否恢复")
        else:
            watch.append("成交额不低于均值，留意活跃度能否延续")
        watch.append(LABELS["confirm_activity"])
    else:
        watch.append("不能按开盘价假定成交")

    # Use the rule status from the release, never thresholds in today's configuration.
    if turnover == "watch":
        cancel.append(
            f"信号日换手未达标（{cid}.watch_turnover_sufficient），"
            "开盘后若无法确认有足够成交支持执行则放弃"
        )
    elif turnover == "met":
        watch.append(f"信号日换手达标（{cid}.watch_turnover_sufficient），开盘后仍需复核")
    else:
        watch.append("换手条件待核实")
    if volatility is None:
        watch.append("二十日实现波动率待核实")
    else:
        watch.append(f"二十日实现波动率 {volatility * 100:.5g}%（{cid}.realized_volatility）")
    for key in ("risk_volatility_elevated", "flag_high_volatility"):
        if facts.get(key) == "triggered":
            cancel.append(f"波动偏高（{cid}.{key}），若价格波动导致限价条件无法满足则放弃")
            break
    if "adverse_event" in pick["cancel_rule_ids"]:
        cancel.append(LABELS["adverse_event"])

    if trend is None or amount is None:
        review.append("均线与成交额证据不全，量价反转条件待核实")
    elif "trend_reversal" in pick["review_rule_ids"]:
        if trend < 0:
            # Remaining below the average is not a fresh break of the moving average.
            review.append(
                "信号日已在 MA20 下方，先复核后续收盘能否重回均线。"
                "若收盘重回均线后又收于均线下方且量能减弱，"
                "在下一可卖时点复核退出"
            )
        else:
            review.append(LABELS["trend_reversal"])
        review.append(f"依据 {cid}.ma20_ratio、{cid}.amount_ratio_20d")

    return [
        ("次日观察", "。".join(watch)),
        ("放弃条件", "。".join(cancel)),
        ("持有与退出", "。".join(review)),
    ]
