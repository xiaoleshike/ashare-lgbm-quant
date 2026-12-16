"""Stateless, budgeted two-round screening requests."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from ashare_quant.config.settings import AppSettings, ScreeningSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash

from .budget import Budget, charge, estimate
from .contract import COMPARISON_GUIDE, comparison_guide, instructions, schema, validate_first
from .evidence import Evidence
from .transport import Reply, ScreenError, send

type Payload = dict[str, Any]
type Sender = Callable[[Path, Payload, float], Reply]


class Receipt(BaseModel):
    """Remote generation metadata. Only validated structured data may be published."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    request_id: str
    request_hash: str
    reply: Reply
    micro_usd: int
    elapsed_ms: int

    def verify(self, body: Payload) -> None:
        """Bind a checkpoint to the exact query, expected provider and billed usage."""
        if (
            self.request_hash != canonical_payload_hash(body)
            or self.reply.model != body["model"]
            or self.reply.output_tokens > body["max_output_tokens"]
            or self.micro_usd != charge(self.reply)
            or self.micro_usd > estimate(body)
            or self.elapsed_ms < 0
            or not re.fullmatch(r"resp_[a-zA-Z0-9_-]{1,160}", self.reply.response_id)
        ):
            raise DataValidationError("invalid screening receipt")


def _body(
    options: ScreeningSettings,
    name: str,
    effort: str,
    limit: int,
    prompt: str,
    payload: Payload,
    output: Payload,
) -> Payload:
    return {
        "model": options.model,
        "store": False,
        "service_tier": "default",
        "instructions": prompt,
        "input": json.dumps(
            payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False, sort_keys=True
        ),
        "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": output}},
        "reasoning": {"effort": effort},
        "max_output_tokens": limit,
    }


def probe_body(options: ScreeningSettings) -> Payload:
    """No source data, no tools, one short contract probe."""
    return _body(
        options,
        "screen_probe",
        "low",
        512,
        "Return the synthetic ID of the larger number as choice and as the sole checks entry.",
        {"alpha": 1, "beta": 2},
        {
            "type": "object",
            "$defs": {"option": {"type": "string", "enum": ["alpha", "beta"]}},
            "properties": {
                "choice": {"$ref": "#/$defs/option"},
                "checks": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 1,
                    "items": {
                        "anyOf": [{"type": "string", "pattern": "^[a-z]+$"}, {"type": "null"}]
                    },
                },
            },
            "required": ["choice", "checks"],
            "additionalProperties": False,
        },
    )


def _prompt(options: ScreeningSettings, stage: int) -> str:
    if stage == 2 and options.prompt_version == "screen-v2":
        return instructions(2) + COMPARISON_GUIDE
    return instructions(stage)


def request_body(
    options: ScreeningSettings, batch: Evidence, first: Payload | None = None
) -> Payload:
    if len(batch.codes) < 5:
        raise DataValidationError("INSUFFICIENT")
    if first is None:
        return _body(
            options,
            "pool_review",
            options.first_effort,
            options.first_output_tokens,
            instructions(1),
            batch.remote(),
            schema(1),
        )
    ids = validate_first(batch, first)
    if not ids:
        raise DataValidationError("INSUFFICIENT")
    payload = {**batch.remote(ids), "reviews": first["reviews"], "baseline": batch.baseline}
    if options.prompt_version == "screen-v2":
        payload.update(comparison_guide(batch, first))
    return _body(
        options,
        "select_five",
        options.second_effort,
        options.second_output_tokens,
        _prompt(options, 2),
        payload,
        schema(2),
    )


def protocol(options: ScreeningSettings) -> Payload:
    """Generation semantics, intentionally independent of budget, mode and location."""
    return {
        "options": options.model_dump(
            mode="json",
            include={
                "model",
                "prompt_version",
                "evidence_version",
                "first_effort",
                "second_effort",
                "first_output_tokens",
                "second_output_tokens",
            },
        ),
        "rounds": [canonical_payload_hash([_prompt(options, n), schema(n)]) for n in (1, 2)],
        "rules": "eligible10-union-baseline5-v1",
        "cutoff": "next-session-0930-v1",
        "endpoint": "https://api.openai.com/v1/responses",
        "store": False,
        "service_tier": "default",
    }


def screen_id(options: ScreeningSettings, batch: Evidence) -> str:
    return canonical_payload_hash([batch.digest, protocol(options)])


def utc_now() -> datetime:
    return datetime.now(UTC)


class Client:
    def __init__(
        self,
        settings: AppSettings,
        project_root: Path,
        *,
        sender: Sender = send,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.options = settings.research.screening
        self.project_root = project_root
        self.sender = sender
        self.now = now
        self.budget = Budget(settings.paths.runs, self.options.daily_usd, self.options.monthly_usd)
        self.deadline = time.monotonic() + self.options.task_timeout_seconds

    def request(self, body: Payload, request_id: str, *, retry: bool = True) -> Receipt:
        if self.options.mode == "disabled":
            raise ScreenError("DISABLED")
        started = time.monotonic()
        deadline = min(self.deadline, started + self.options.round_timeout_seconds)
        digest = canonical_payload_hash(body)
        for attempt in range(2):
            key = f"{request_id}-{attempt}"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ScreenError("DEADLINE")
            self.budget.reserve(key, body, self.now())
            try:
                reply = self.sender(self.project_root, body, remaining)
            except ScreenError as exc:
                if exc.usage is not None:
                    self.budget.settle(key, exc.usage)
                elif exc.code in {"CREDENTIAL", "AUTH", "RATE_LIMIT"}:
                    self.budget.release(key)
                wait = exc.retry_after
                if (
                    attempt == 0
                    and retry
                    and exc.code == "RATE_LIMIT"
                    and wait is not None
                    and 0 <= wait < deadline - time.monotonic()
                ):
                    time.sleep(wait)
                    continue
                raise
            except Exception:
                raise ScreenError("UNKNOWN") from None
            cost = self.budget.settle(key, reply)
            if reply.model != self.options.model:
                raise ScreenError("MODEL")
            if reply.output_tokens > body["max_output_tokens"] or cost > estimate(body):
                raise ScreenError("USAGE")
            if time.monotonic() > deadline:
                raise ScreenError("DEADLINE")
            receipt = Receipt(
                request_id=key,
                request_hash=digest,
                reply=reply,
                micro_usd=cost,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            )
            receipt.verify(body)
            return receipt
        raise ScreenError("RATE_LIMIT")


def preview(options: ScreeningSettings, batch: Evidence) -> Payload:
    """Round two depends on the first response, so its final reserve is still unknown."""
    ready = len(batch.codes) >= 5
    planned = 60000 * 8 + (options.first_output_tokens + options.second_output_tokens) * 40
    return {
        "status": "PREVIEW" if ready else "INSUFFICIENT",
        "screen_id": screen_id(options, batch),
        "as_of": batch.as_of,
        "production_run_id": batch.run_id,
        "candidates": len(batch.codes),
        "expires_at": batch.expires_at,
        "monitor_status": batch.monitor_status,
        "fields": sorted({f for facts in batch.facts.values() for f in facts}),
        "first_reserve_micro_usd": estimate(request_body(options, batch)) if ready else 0,
        "two_round_plan_micro_usd": planned if ready else 0,
        "daily_limit_usd": options.daily_usd,
        "monthly_limit_usd": options.monthly_usd,
    }
