"""Deterministic presentation of the local, validated screening snapshot."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from html import escape
from typing import Any
from zoneinfo import ZoneInfo

from ashare_quant.data.exceptions import DataValidationError

from .conditions import local_conditions
from .contract import LABELS, validate_first, validate_second
from .evidence import Evidence

_FIELDS = {
    "score": "量化分数",
    "ma20_ratio": "收盘偏离 MA20",
    "open_gap": "信号日开盘缺口",
    "short_return": "五日收益",
    "realized_volatility": "二十日波动率",
    "amount_ratio_20d": "成交额相对二十日均值",
    "amihud_20d": "二十日非流动性",
    "turnover_rate": "换手率",
    "total_mv": "总市值",
    "close": "未复权收盘",
    "market_return": "沪深300收益",
    "industry_return": "行业收益",
    "industry": "行业",
    "pe_ttm": "滚动市盈率",
    "pb": "市净率",
    "strength": "信号强度",
    "confidence": "历史支持度",
    "pos": "正向贡献",
    "neg": "负向贡献",
}
_RULES = {
    "open_gap_within_range": "信号日开盘缺口在范围内",
    "at_or_above_ma20": "收盘不低于 MA20",
    "amount_activity_sufficient": "成交额达标",
    "turnover_sufficient": "换手达标",
    "liquidity_pressure_acceptable": "流动性压力可接受",
    "short_return_elevated": "近期涨幅偏高",
    "volatility_elevated": "波动偏高",
    "amount_activity_declining": "成交活跃度下降",
    "liquidity_pressure_high": "流动性压力较高",
    "missing_daily_data": "缺少当日行情",
    "abnormal_recent_return": "当日涨跌异常",
    "high_volatility": "近期波动较高",
    "low_liquidity": "成交额偏低",
    "limit_up": "当日触及涨停",
    "missing_universe_metadata": "股票池信息缺失",
    "missing_market_cap": "市值缺失",
}
_VALUES = {
    "strong": "强",
    "moderate": "中等",
    "weak": "弱",
    "high": "高",
    "medium": "中",
    "low": "低",
    "met": "满足",
    "watch": "待观察",
    "triggered": "触发",
}
_STATUS = {
    "READY": "待人工复核",
    "INSUFFICIENT": "合格候选不足五只，未生成精选五只",
    "EXPIRED": "已过期，仅供复盘，不再适用于开盘决策",
}
_COLUMNS = ("名次", "量化前五", "GPT 精选五只", "原候选排名", "变动")


@dataclass(frozen=True)
class _View:
    title: str
    notice: str
    meta: list[str]
    rows: list[tuple[str, ...]]
    changes: list[str]
    cards: list[tuple[str, list[tuple[str, str]]]]


def _label(field: str) -> str:
    if field.startswith(("pos", "neg")):
        return _FIELDS[field[:3]]
    return _FIELDS.get(field, _RULES.get(field.partition("_")[2], field))


def _fact(batch: Evidence, ref: str) -> str:
    cid, key = ref.split(".")
    value = batch.facts[cid][key]
    if isinstance(value, str):
        text = _VALUES.get(value, value)
    elif key in {"realized_volatility", "ma20_ratio", "short_return", "market_return", "open_gap"}:
        text = f"{value:.2%}"
    else:
        unit = {
            "amount_ratio_20d": " 倍",
            "turnover_rate": "%",
            "close": " 元",
            "total_mv": " 万元",
        }
        text = f"{value:.8g}{unit.get(key, '')}"
    return f"{_label(key)} {text}（{ref}）"


def _basis(batch: Evidence, review: dict[str, Any], side: str) -> str:
    return (
        "、".join(_fact(batch, ref) for basis in review[side] for ref in basis["fact_ids"])
        or "未取得可核实证据"
    )


def _card(
    batch: Evidence,
    pick: dict[str, Any],
    review: dict[str, Any],
    active: bool,
) -> tuple[str, list[tuple[str, str]]]:
    cid, alt = pick["candidate_id"], pick["alternative_id"]
    rank = pick["ai_rank"]
    title = f"第 {rank} 名 · {batch.codes[cid]} · 原候选第 {batch.facts[cid]['rank']} 名"
    title += f" · 全市场模型第 {batch.facts[cid]['model_rank']} 名"
    preference = LABELS[pick["why_preferred"]]
    if alt:
        name = "首位备选" if rank == 5 else "备选"
        preference = f"与{name} {batch.codes[alt]}（{alt}）相比，{preference}"
    cited = {
        ref
        for side in ("supports", "counterevidence")
        for basis in review[side]
        for ref in basis["fact_ids"]
    }
    comparison = [_fact(batch, ref) for ref in pick["evidence_ids"] if ref not in cited]
    details = [
        ("入选依据", LABELS[pick["thesis"]] + "。" + _basis(batch, review, "supports")),
        ("反证", _basis(batch, review, "counterevidence")),
        ("取舍", preference),
    ]
    if comparison:
        details.append(("对照证据", "、".join(comparison)))
    if batch.local_review is not None:
        code = batch.codes[cid]
        if active:
            details.extend(local_conditions(batch, pick))
        details.append(("财报核对", batch.local_review.financial[code]))
        details.append(("公告核对", batch.local_review.announcements[code]))
    elif active:
        for label, rule in (
            ("次日观察", "watch"),
            ("放弃条件", "cancel"),
            ("持有与退出", "review"),
        ):
            details.append((label, "。".join(LABELS[k] for k in pick[f"{rule}_rule_ids"])))
    unknown = sorted(set(batch.missing[cid]) - {"announcements", "financial_statements"})
    if unknown:
        details.append(("另缺", "、".join(dict.fromkeys(map(_label, unknown)))))
    return title, details


def _view(report: dict[str, Any]) -> _View:
    batch = Evidence.model_validate(report["batch"])
    if batch.local_review is not None:
        batch.local_review.verify(batch.as_of, tuple(batch.codes.values()))
    status, picks, reviews = report["status"], report["picks"], report["reviews"]
    first = {"reviews": reviews}
    if picks:
        if status not in {"READY", "EXPIRED"}:
            raise DataValidationError("unexpected screening selections")
        validate_second(batch, first, {"picks": picks, "disputed_ids": []})
    elif (
        status not in {"INSUFFICIENT", "EXPIRED"}
        or (not reviews and len(batch.codes) >= 5)
        or (reviews and validate_first(batch, first))
    ):
        raise DataValidationError("missing screening selections")
    reviewed = {r["candidate_id"]: r for r in reviews}
    selected = [p["candidate_id"] for p in picks]
    baseline = batch.baseline
    eligible = sum(review["disposition"] == "eligible" for review in reviews)
    coverage = f"首轮覆盖 {len(reviews)}/{len(batch.codes)} 只"
    if reviews:
        coverage += f"，合格 {eligible} 只"
    zone = ZoneInfo(batch.timezone)
    local_completion = datetime.fromisoformat(report["completed_at"]).astimezone(zone)
    meta = [
        f"信号日 {batch.as_of} · {coverage} · 监控 {batch.monitor_status}",
        f"证据截止 {batch.cutoff} · 精筛完成 {local_completion.isoformat(timespec='seconds')}",
        f"有效至 {batch.expires_at}（{batch.timezone}） · 入场参考 {batch.entry} · "
        f"H{batch.horizon} 复核日 {batch.exit_session}",
        f"生产运行 {batch.run_id} · 精筛版本 {report['screen_id']} · "
        f"费用 {report['micro_usd'] / 1e6:.6f} 美元",
    ]
    rows: list[tuple[str, ...]] = []
    changes: list[str] = []
    for index, original in enumerate(baseline):
        cid = selected[index] if selected else None
        rows.append(
            (
                str(index + 1),
                batch.codes[original],
                batch.codes[cid] if cid else "—",
                str(batch.facts[cid]["rank"]) if cid else "—",
                ("保留" if cid in baseline else "调入") if cid else "—",
            )
        )
        if cid and cid not in baseline:
            pick = picks[index]
            changes.append(
                f"调入 {batch.codes[cid]} · {LABELS[pick['thesis']]}，"
                f"{LABELS[pick['why_preferred']]}"
            )
        if selected and original not in selected:
            review = reviewed[original]
            reason = (
                LABELS[review["reason_codes"][0]]
                if review["disposition"] == "exclude"
                else (f"首轮第 {review['review_rank']} 名，复核未入选五只")
            )
            changes.append(
                f"调出 {batch.codes[original]} · {reason}。"
                f"反证为{_basis(batch, review, 'counterevidence')}"
            )
    if selected and not changes:
        changes.append("与量化前五名单相同，未调入或调出。")
    if not selected:
        if not reviews:
            changes.append(f"原候选池仅 {len(batch.codes)} 只，未发起远程评审。")
        else:
            for reason in ("risk", "missing"):
                count = sum(review["reason_codes"] == [reason] for review in reviews)
                if count:
                    changes.append(f"{LABELS[reason]} {count} 只。")
    cards = [_card(batch, p, reviewed[p["candidate_id"]], status == "READY") for p in picks]
    limits = "公告风险待核实，财报与行业信息未核验。"
    if batch.local_review is not None:
        limits = (
            "操作条件按本股信号日证据细化。财报和公告仅供本地核对，未参与模型排名。行业信息未核验。"
        )
    return _View(
        "GPT 精选五只",
        f"{_STATUS[status]} · {status}。{limits}仅供研究，须人工复核，不自动下单。",
        meta,
        rows,
        changes,
        cards,
    )


def _md(value: str) -> str:
    text = escape(" ".join(value.splitlines()), quote=False)
    return re.sub(r"([\\`*\[\]|])", r"\\\1", text)


def markdown(report: dict[str, Any]) -> str:
    """Render a byte-replayable report. The caller supplies the validated status."""
    view = _view(report)
    lines = [f"# {view.title}", "", f"**{view.notice}**", ""]
    lines.extend("- " + _md(item) for item in view.meta)
    lines.extend(["", "| " + " | ".join(_COLUMNS) + " |", "| --- | --- | --- | --- | --- |"])
    lines.extend("| " + " | ".join(map(_md, row)) + " |" for row in view.rows)
    lines.append("")
    lines.extend("- " + _md(item) for item in view.changes)
    for title, details in view.cards:
        lines.extend(["", "## " + _md(title), ""])
        lines.extend(f"- **{name}**　{_md(value)}" for name, value in details)
    return "\n".join(lines) + "\n"


def html_section(report: dict[str, Any]) -> str:
    """Build a local HTML fragment with no active content or model-supplied markup."""
    view = _view(report)
    parts = [
        f'<section id="gpt-screen" class="model"><h2>{view.title}</h2>',
        f'<p class="notice">{view.notice}</p>',
        *(f'<p class="muted">{escape(item)}</p>' for item in view.meta),
        '<div class="table-wrap"><table><thead><tr>',
        *(f"<th>{name}</th>" for name in _COLUMNS),
        "</tr></thead><tbody>",
    ]
    for row in view.rows:
        parts.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>")
    parts.append("</tbody></table></div>")
    parts.extend(f"<p>{escape(item)}</p>" for item in view.changes)
    for title, details in view.cards:
        parts.append(f'<article><h3 class="score">{escape(title)}</h3>')
        for label, text in details:
            parts.append(f"<p><strong>{label}</strong>　{escape(text)}</p>")
        parts.append("</article>")
    return "\n".join([*parts, "</section>"])


def card_page(report: dict[str, Any]) -> str:
    """Self-contained publication snapshot. Live status is resolved by the daily reader."""
    return (
        """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>GPT 精选五只 · 人工复核</title>
<style>
body{font:16px/1.7 system-ui,sans-serif;color:#183249;background:#f3f6f8;
max-width:960px;margin:auto;padding:1.2rem;overflow-wrap:anywhere}
article,.table-wrap{background:white;border:1px solid #dae3e9;padding:1rem;
border-radius:.6rem;margin:1rem 0;overflow:auto;break-inside:avoid}
h2,h3,strong{color:#075958} h3{margin:0} strong{margin-right:.6rem}
table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{border-bottom:1px solid #dae3e9;text-align:left;padding:.4rem}
.muted{font-size:.9em;color:#475e72}.notice{background:#fff4d9;padding:.75rem}
</style>
<body><p class="notice">静态存档显示生成时状态。超过下方有效时间后仅供复盘。</p>
"""
        + html_section(report)
        + "\n</body></html>\n"
    )
