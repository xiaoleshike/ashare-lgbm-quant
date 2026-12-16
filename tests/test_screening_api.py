import json
from datetime import UTC, datetime

import pytest
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_evidence import fixture_settings

from ashare_quant.config.settings import ScreeningSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.research.screening.api import Client, probe_body, request_body, screen_id
from ashare_quant.research.screening.budget import estimate
from ashare_quant.research.screening.contract import validate_first, validate_second
from ashare_quant.research.screening.evidence import build_evidence
from ashare_quant.research.screening.transport import Reply, ScreenError

NOW = datetime(2024, 1, 2, 11, tzinfo=UTC)


def fake_reply(body, data):
    return Reply(
        response_id="resp_" + body["text"]["format"]["name"],
        model=body["model"],
        input_tokens=1500,
        output_tokens=300,
        cached_tokens=100,
        cache_write_tokens=100,
        data=data,
    )


def test_two_complete_requests(tmp_path):
    settings = fixture_settings(tmp_path)
    batch = build_evidence(settings, "20240102", "fixture_run")
    options = ScreeningSettings(mode="manual")
    settings.research.screening = options
    assert screen_id(options, batch) == screen_id(ScreeningSettings(), batch)
    calls = []

    def send(root, body, timeout):
        assert root == tmp_path and 0 < timeout <= 180
        assert body["store"] is False
        assert body["service_tier"] == "default"
        assert not set(body) & {"tools", "messages", "max_tokens", "temperature"}
        assert body["text"]["format"]["strict"] is True
        calls.append(body)
        return fake_reply(body, fake_first(batch) if len(calls) == 1 else fake_second(batch))

    client = Client(settings, tmp_path, sender=send, now=lambda: NOW)
    first = client.request(request_body(options, batch), "first")
    shortlist = validate_first(batch, first.reply.data)
    second = client.request(request_body(options, batch, first.reply.data), "second")
    validate_second(batch, first.reply.data, second.reply.data)
    selected = [item["candidate_id"] for item in second.reply.data["picks"]]
    assert "000037.SZ" in {batch.codes[cid] for cid in selected}
    assert [x["reasoning"]["effort"] for x in calls] == ["medium", "high"]
    assert sum(estimate(body) for body in calls) < 2000000
    assert set(json.loads(calls[0]["input"])["facts"]) == set(batch.codes)
    two = json.loads(calls[1]["input"])
    assert set(two["facts"]) == set(shortlist)
    assert set(batch.baseline) <= set(shortlist) and len(shortlist) <= 15
    assert len(two["reviews"]) == 50
    assert client.budget.totals(NOW)["daily_micro_usd"] == first.micro_usd + second.micro_usd


@pytest.mark.parametrize("code", ["RATE_LIMIT", "UNKNOWN", "REFUSED", "CREDENTIAL", "AUTH"])
def test_one_retry_only_when_clearly_unaccepted(tmp_path, code):
    settings = fixture_settings(tmp_path, 0)
    settings.research.screening = ScreeningSettings(mode="manual")
    calls = []

    def fail(*args):
        calls.append(True)
        raise ScreenError(code, 0)

    client = Client(settings, tmp_path, sender=fail, now=lambda: NOW)
    body = probe_body(client.options)
    with pytest.raises(ScreenError, match=code):
        client.request(body, "fixture")
    assert len(calls) == (2 if code == "RATE_LIMIT" else 1)
    held = code in {"UNKNOWN", "REFUSED"}
    assert client.budget.totals(NOW)["daily_micro_usd"] == (estimate(body) if held else 0)


def test_disabled_short_and_budget_do_not_call(tmp_path):
    settings = fixture_settings(tmp_path, 4)
    batch = build_evidence(settings, "20240102", "fixture_run")

    def unused(*args):
        pytest.fail("should not send")

    client = Client(settings, tmp_path, sender=unused)
    with pytest.raises(ScreenError, match="DISABLED"):
        client.request(probe_body(client.options), "disabled")
    with pytest.raises(DataValidationError, match="INSUFFICIENT"):
        request_body(client.options, batch)
    settings.research.screening = ScreeningSettings(mode="manual", daily_usd=0.001)
    client = Client(settings, tmp_path, sender=unused)
    with pytest.raises(DataValidationError, match="BUDGET"):
        client.request(probe_body(client.options), "budget")


def test_probe_has_no_inputs_and_does_not_retry(tmp_path):
    settings = fixture_settings(tmp_path, 0)
    settings.research.screening = ScreeningSettings(mode="manual")
    calls = []

    def send(root, body, timeout):
        calls.append(body)
        assert json.loads(body["input"]) == {"alpha": 1, "beta": 2}
        raise ScreenError("RATE_LIMIT", 0)

    client = Client(settings, tmp_path, sender=send, now=lambda: NOW)
    with pytest.raises(ScreenError, match="RATE_LIMIT"):
        client.request(probe_body(client.options), "one-probe", retry=False)
    assert len(calls) == 1


def test_refused_with_known_usage_settles_without_text(tmp_path):
    settings = fixture_settings(tmp_path, 0)
    settings.research.screening = ScreeningSettings(mode="manual")
    body = probe_body(settings.research.screening)
    usage = fake_reply(body, {})

    def refuse(*args):
        raise ScreenError("REFUSED", usage=usage)

    client = Client(settings, tmp_path, sender=refuse, now=lambda: NOW)
    with pytest.raises(ScreenError, match="REFUSED"):
        client.request(body, "refused")
    totals = client.budget.totals(NOW)
    assert totals["daily_reserved_micro_usd"] == 0
    assert totals["daily_micro_usd"] == 23440
