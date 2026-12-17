"""Freeze a projection of a single validated release under the writer's lock."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, SerializerFunctionWrapHandler, model_serializer

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features.registry import FEATURE_REGISTRY, INDUSTRY_FEATURE_DISABLED_REASON
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.orchestration.lock import (
    configured_production_lock_path,
    production_lock,
    production_runs_root,
)

from .enrichment import enrich, resolve_sessions
from .local_review import LocalReview
from .sources import load_sources

type Facts = dict[str, str | float | int]
TECH = {
    "ma20_ratio": "fraction",
    "open_gap": "fraction",
    "short_return": "5 sessions fraction",
    "realized_volatility": "20 sessions fraction",
    "amount_ratio_20d": "multiple",
    "amihud_20d": "illiquidity",
    "turnover_rate": "percent",
    "total_mv": "10k CNY",
}
SUPPLEMENT = {
    "close": "CNY unadjusted",
    "pe_ttm": "multiple",
    "pb": "multiple",
    "industry": "peer group",
    "market_return": "CSI 300 session fraction (reference)",
    "industry_return": "session fraction",
}
UNITS = {
    **TECH,
    **SUPPLEMENT,
    "score": "model score",
    "rank": "candidate rank",
    "model_rank": "universe rank",
    "strength": "ordinal",
    "confidence": "history support",
    "pos/neg": "feature name and signed raw SHAP",
    "watch/risk/flag": "T session status",
}
RULES = {
    "open_gap_within_range",
    "at_or_above_ma20",
    "amount_activity_sufficient",
    "turnover_sufficient",
    "liquidity_pressure_acceptable",
    "short_return_elevated",
    "volatility_elevated",
    "amount_activity_declining",
    "liquidity_pressure_high",
}
FLAGS = {
    "missing_daily_data",
    "abnormal_recent_return",
    "high_volatility",
    "low_liquidity",
    "limit_up",
    "missing_universe_metadata",
    "missing_market_cap",
}
FEATURES = {
    spec.name
    for spec in FEATURE_REGISTRY
    if set(spec.source_datasets) <= {"daily", "daily_basic", "adj_factor"}
}


class Evidence(BaseModel):
    """Local release. Only remote() can supply inputs to the Responses adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    as_of: str
    run_id: str
    model_id: str
    feature_hash: str
    config_hash: str
    horizon: int
    cutoff: str
    published_at: str
    timezone: str
    entry: str
    exit_session: str
    expires_at: str
    monitor_status: str
    source_hashes: dict[str, str]
    codes: dict[str, str]
    facts: dict[str, Facts]
    missing: dict[str, dict[str, str]]
    units: dict[str, str]
    origins: dict[str, str]
    local_review: LocalReview | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Old pilots must replay byte-for-byte, including the absence of this field.
        result: dict[str, Any] = handler(self)
        if self.local_review is None:
            result.pop("local_review", None)
        return result

    @property
    def digest(self) -> str:
        # A manifest can contain absolute paths and operational timestamps. Keep
        # its exact bytes bound on read-back without deriving paid IDs from them.
        return canonical_payload_hash(
            self.model_dump(mode="json", exclude={"source_hashes", "published_at", "local_review"})
        )

    @property
    def baseline(self) -> list[str]:
        return sorted(self.facts, key=lambda cid: int(self.facts[cid]["rank"]))[:5]

    def remote(self, ids: list[str] | None = None) -> dict[str, Any]:
        """Every fact ID is the pair <alias>.<field>, scoped to this T snapshot."""
        return {
            "signal": self.as_of,
            "horizon": self.horizon,
            "units": self.units,
            "unverified": ["announcements", "financial_statements"],
            "facts": {
                cid: row for cid, row in sorted(self.facts.items()) if ids is None or cid in ids
            },
        }


def _finite(value: object) -> float | None:
    if type(value) in (float, int) and isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _project(
    stock: dict[str, Any],
    flags: list[str],
    extra: dict[str, str | float | None],
    groups: dict[str, str],
) -> tuple[Facts, dict[str, str]]:
    row: Facts = {
        "rank": stock["candidate_rank"],
        "model_rank": stock["model_rank"],
        "score": float(stock["prediction_score"]),
    }
    absent = {"announcements": "no_verified_coverage", "financial_statements": "not_qualified"}
    for source, field, allowed in (
        ("signal_strength", "strength", {"strong", "moderate", "weak"}),
        ("confidence", "confidence", {"high", "medium", "low"}),
    ):
        if stock.get(source) in allowed:
            row[field] = stock[source]
        else:
            absent[field] = "not_available"
    for key in (*TECH, *SUPPLEMENT):
        raw = stock.get("technical_state", {}).get(key) if key in TECH else extra.get(key)
        if key == "industry" and isinstance(raw, str) and raw in groups:
            row[key] = groups[raw]
        elif key != "industry" and (value := _finite(raw)) is not None:
            row[key] = value
        else:
            absent[key] = (
                INDUSTRY_FEATURE_DISABLED_REASON
                if key.startswith("industry")
                else "not_verified_at_cutoff"
            )
    for prefix, source in (("pos", "positive_contributions"), ("neg", "negative_contributions")):
        for i, item in enumerate(stock.get(source, []), 1):
            name = item.get("feature")
            delta = _finite(item.get("shap"))
            if (
                name in FEATURES
                and delta is not None
                and (delta > 0 if prefix == "pos" else delta < 0)
            ):
                row[f"{prefix}{i}"] = f"{name} {delta:+.6g}"
            else:
                absent[f"{prefix}{i}"] = "not_qualified"
        if not stock.get(source):
            absent[prefix] = "not_available"
    for item in stock.get("watch_entry_conditions", []):
        if item.get("rule") in RULES and item.get("status") in {"met", "watch"}:
            row["watch_" + item["rule"]] = item["status"]
    for item in stock.get("risk_observations", []):
        if item.get("rule") in RULES:
            row["risk_" + item["rule"]] = "triggered"
    for flag in flags:
        if flag in FLAGS:
            row["flag_" + flag] = "triggered"
    return row, absent


def capture(settings: AppSettings, as_of: str, run_id: str) -> Evidence:
    """Capture while the caller holds the configured production lock."""
    p = settings.paths
    if not re.fullmatch(r"[0-9]{8}", as_of) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", run_id
    ):
        raise DataValidationError("invalid screening source identity")
    src = load_sources(p.reports, production_runs_root(p.paper_trading), as_of, run_id)
    tz = settings.production.timezone
    zone = ZoneInfo(tz)
    cutoff = datetime.fromisoformat(src["cutoff"])
    if (
        tz != "Asia/Shanghai"
        or src["horizon"] != 5
        or cutoff.utcoffset() is None
        or cutoff.astimezone(zone).strftime("%Y%m%d") != as_of
    ):
        raise DataValidationError("unsupported evidence cutoff or horizon")
    entry, exit_session = resolve_sessions(p.parquet_store, as_of)
    expiry = datetime.strptime(entry, "%Y%m%d").replace(hour=9, minute=30, tzinfo=zone)
    stocks = {stock["ts_code"]: stock for stock in src["stocks"]}
    ordered = sorted(stocks, key=lambda code: canonical_payload_hash([as_of, code]))
    local = None
    if src["local_review"] is not None:
        try:
            local = LocalReview.model_validate(src["local_review"])
        except ValueError:
            raise DataValidationError("invalid screening local review") from None
        local.verify(as_of, tuple(ordered))
    codes = {f"c{i:02}": code for i, code in enumerate(ordered, 1)}
    # A trade_date alone cannot establish that the release saw this revision.
    # Old releases without a sealed projection cannot consume today's raw values.
    expected = src.get("supplement_digest")
    extra = enrich(p.parquet_store, p.processed_data, as_of, tuple(ordered)) if expected else {}
    if expected is not None and canonical_payload_hash(extra) != expected:
        raise DataValidationError("screening raw projection changed since production")
    industries = sorted(
        {name for item in extra.values() if isinstance(name := item.get("industry"), str) and name}
    )
    groups = {name: f"group{i}" for i, name in enumerate(industries, 1)}
    facts: dict[str, Facts] = {}
    missing: dict[str, dict[str, str]] = {}
    for cid, code in codes.items():
        facts[cid], missing[cid] = _project(
            stocks[code], src["risk_flags"].get(code, []), extra.get(code, {}), groups
        )
    if src != load_sources(p.reports, production_runs_root(p.paper_trading), as_of, run_id):
        raise DataValidationError("production release changed during capture")
    return Evidence(
        as_of=as_of,
        run_id=run_id,
        model_id=src["model_id"],
        feature_hash=src["feature_hash"],
        config_hash=src["config_hash"],
        horizon=src["horizon"],
        cutoff=src["cutoff"],
        timezone=tz,
        published_at=src["published_at"],
        entry=entry,
        exit_session=exit_session,
        expires_at=expiry.isoformat(),
        monitor_status=src["monitor_status"],
        source_hashes=src["source_hashes"],
        codes=codes,
        local_review=local,
        facts=facts,
        missing=missing,
        units=UNITS,
        origins={
            "default": "decision.json / explanations.json",
            "flag": "research_summary.json",
            **dict.fromkeys(SUPPLEMENT, "local session projection"),
        },
    )


def build_evidence(settings: AppSettings, as_of: str, run_id: str) -> Evidence:
    with production_lock(
        configured_production_lock_path(settings.paths.runs),
        command="research-agent screen capture",
    ):
        return capture(settings, as_of, run_id)
