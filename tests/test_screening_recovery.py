"""A second comparison can never silently regenerate the pool or rescue an invalid selection."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from tests.test_screening_api import NOW
from tests.test_screening_service import SOURCE, scenario

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.research.screening import service
from ashare_quant.research.screening.api import Client, screen_id
from ashare_quant.research.screening.recovery import preview_recovery
from ashare_quant.research.screening.transport import ScreenError


def _failed(root: Path):
    settings, batch, client, calls = scenario(root)
    service.probe(settings, client=client)
    sender = client.sender

    def fail(project, body, timeout):
        reply = sender(project, body, timeout)
        if body["text"]["format"]["name"] == "select_five":
            reply.data["picks"][-1]["why_preferred"] = "higher_score"
            reply.data["picks"][-1]["evidence_ids"] += ["c46.score", "c24.score"]
        return reply

    client.sender = fail
    original = screen_id(client.options, batch)
    with pytest.raises(DataValidationError, match="unsupported quantitative comparison"):
        service.execute(settings, *SOURCE, client=client)
    before = settings.paths.runs / "ai_screening" / SOURCE[0] / original
    failure = json.loads((before / "step_2.json").read_text())
    assert failure["status"] == "INVALID"
    assert failure["failed_check"] == "unsupported quantitative comparison"
    assert len(failure["diagnostics"]["picks"]) == 5
    assert not (settings.paths.reports / "ai_screening").exists()
    assert calls == ["screen_probe", "pool_review", "select_five"]
    settings.research.screening = client.options.model_copy(update={"prompt_version": "screen-v2"})
    return settings, batch, sender, calls, original, before


def test_reuse_only_verified_first_round(tmp_path):
    settings, batch, sender, calls, original, before = _failed(tmp_path)
    prior = {p.name: p.read_bytes() for p in before.glob("*.json")}
    summary = preview_recovery(settings, batch, original)
    assert summary["review_count"] == 50 and summary["screen_id"] != original

    def compare(project, body, timeout):
        assert body["text"]["format"]["name"] == "select_five"
        data = json.loads(body["input"])
        assert data["eligible_order"][4] == "c46"
        guide = data["comparison_guide"]["c46"]
        assert "stronger_activity" in guide["beats"]["c24"]
        assert "higher_score" not in guide["beats"]["c24"]
        assert guide["support"]["activity"] == ["c46.amount_ratio_20d"]
        return sender(project, body, timeout)

    client = Client(settings, tmp_path, sender=compare, now=lambda: NOW)
    for _ in range(2):
        report = service.execute(settings, *SOURCE, client=client, resume_first=original)
        assert report["status"] == "READY"
        assert report["screen_id"] == summary["screen_id"]
    assert calls == ["screen_probe", "pool_review", "select_five", "select_five"]
    assert prior == {p.name: p.read_bytes() for p in before.glob("*.json")}
    assert client.budget.totals(NOW)["daily_micro_usd"] == 4 * 23440


@pytest.mark.parametrize(
    "damage", ["receipt", "changed", "unknown", "dispute", "wrong_id", "different_mode"]
)
def test_recovery_rejects_incompatible_sources_before_call(tmp_path, damage):
    settings, batch, _, _, original, before = _failed(tmp_path)
    if damage == "wrong_id":
        original = "b" * 64
    elif damage == "different_mode":
        settings.research.screening = settings.research.screening.model_copy(
            update={"mode": "automatic"}
        )
    else:
        path = (
            before
            / {
                "receipt": "step_1.json",
                "changed": "batch.json",
                "unknown": "step_2.json",
                "dispute": "step_2.json",
            }[damage]
        )
        row = json.loads(path.read_text())
        if damage == "receipt":
            row["receipt"]["reply"]["data"]["reviews"].pop()
        elif damage == "changed":
            row["monitor_status"] = "replaced"
        else:
            row["status"] = "UNKNOWN" if damage == "unknown" else "SCREEN_REVIEW_REQUIRED"
        path.write_text(json.dumps(row))
    sender = Mock()
    client = Client(settings, tmp_path, sender=sender, now=lambda: NOW)
    with pytest.raises(DataValidationError):
        service.execute(settings, *SOURCE, client=client, resume_first=original)
    sender.assert_not_called()


def test_one_only_even_on_rate_limit(tmp_path):
    settings, _, _, _, original, _ = _failed(tmp_path)
    sender = Mock(side_effect=ScreenError("RATE_LIMIT", 0))
    client = Client(settings, tmp_path, sender=sender, now=lambda: NOW)
    with pytest.raises(ScreenError, match="RATE_LIMIT"):
        service.execute(settings, *SOURCE, client=client, resume_first=original)
    sender.assert_called_once()
