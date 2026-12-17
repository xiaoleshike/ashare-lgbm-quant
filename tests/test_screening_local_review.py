"""Exercise opt-in scope and local-only cards across sealed production and publication."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from tests.screening_fixture import seal_sources
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_api import NOW, fake_reply
from tests.test_screening_financial import _write
from tests.test_screening_projection import DAY, _inputs, _seal_fixture

from ashare_quant.config import settings as config
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.research.decision_support import InvestmentDecisionSupport
from ashare_quant.research.screening import local_review, service
from ashare_quant.research.screening.api import Client, request_body, screen_id
from ashare_quant.research.screening.evidence import build_evidence
from ashare_quant.research.screening.records import read_day
from ashare_quant.utils.manifest import atomic_write_json


def test_only_this_checkout_default_can_opt_in(tmp_path, monkeypatch, caplog):
    default = tmp_path / "config/default.yaml"
    default.parent.mkdir()
    default.write_text("research: {}")
    monkeypatch.setattr(config, "_DEFAULT_FILE", default)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ASHARE_QUANT_CONFIG", raising=False)
    assert config.load_settings().research.screening.mode == "disabled"
    local = default.with_name("screening.local.yaml")
    data = dict(mode="automatic", prompt_version="screen-v2", local_cards=True)
    local.write_text(yaml.safe_dump(data))
    local.chmod(0o600)
    assert config.load_settings(default).research.screening.mode == "disabled"
    data["pilot"] = dict(as_of=DAY, run_id="prior", screen_id="b" * 64)
    local.write_text(yaml.safe_dump(data))
    active = config.load_settings().research.screening
    assert active.mode == "automatic" and active.local_cards and active.pilot.run_id == "prior"
    assert config.load_settings(default).research.screening == active
    assert active.daily_usd == 2 and active.monthly_usd == 40
    other = default.with_name("other.yaml")
    other.write_bytes(default.read_bytes())
    assert config.load_settings(other).research.screening.mode == "disabled"
    with monkeypatch.context() as ctx:
        ctx.chdir(tmp_path / "config")
        assert config.load_settings(default).research.screening.mode == "disabled"
    default.write_text("research: {screening: {mode: disabled}}")
    assert config.load_settings(default).research.screening.mode == "disabled"
    default.write_text("{}")
    local.chmod(0o644)
    assert config.load_settings().research.screening.mode == "disabled"
    local.chmod(0o600)
    local.write_text(yaml.safe_dump({**data, "paths": {"runs": "unsafe_override"}}))
    assert config.load_settings().research.screening.mode == "disabled"
    assert "unsafe_override" not in caplog.text
    local.rename(tmp_path / "copy.yaml")
    local.symlink_to(tmp_path / "copy.yaml")
    assert config.load_settings().research.screening.mode == "disabled"


def test_two_round_requests_are_identical_and_notes_are_frozen(tmp_path, monkeypatch):
    settings, args = _inputs(tmp_path)
    opts = config.ScreeningSettings(mode="manual", prompt_version="screen-v2", local_cards=True)
    settings.research.screening = opts
    raw = settings.paths.parquet_store
    run_id = "fixture_run"
    code = "000001.SZ"
    values = dict(ts_code=code, ann_date="20231101", f_ann_date="20231102", end_date="20230930")
    _write(raw, "income", **values, n_income=20)
    _write(raw, "cashflow", **values, n_cashflow_act=30)
    _write(raw, "balancesheet", **values, total_liab=25, total_assets=100)
    original_decision = InvestmentDecisionSupport(**args, freeze_screening=True).generate(DAY)
    _seal_fixture(tmp_path, original_decision)
    original = build_evidence(settings, DAY, run_id)
    assert "local_review" not in original.model_dump()
    decision = InvestmentDecisionSupport(**args, freeze_screening=True, local_cards=True).generate(
        DAY
    )
    _seal_fixture(tmp_path, decision)
    path = settings.paths.reports / DAY / "decision.json"
    batch = build_evidence(settings, DAY, run_id)
    assert original.source_hashes["decision.json"] != batch.source_hashes["decision.json"]
    assert screen_id(opts, original) == screen_id(opts, batch)
    assert batch.remote() == original.remote()
    assert batch.local_review is not None
    assert "25.00%" in batch.local_review.financial[code]
    assert "1.50 倍" in batch.local_review.financial[code]
    assert "公告覆盖未知" in batch.local_review.announcements[code]
    # Replays can neither consult live sources nor add a later restatement.
    _write(raw, "income", **{**values, "f_ann_date": "20240103"}, n_income=3)
    fail = Mock(side_effect=AssertionError("no live local source during replay"))
    monkeypatch.setattr(local_review, "collect_financial", fail)
    monkeypatch.setattr(local_review, "collect_announcements", fail)
    assert build_evidence(settings, DAY, run_id) == batch
    sent = []
    first = fake_first(original)

    def sender(root, body, timeout):
        name = body["text"]["format"]["name"]
        if name == "screen_probe":
            return fake_reply(body, {"choice": "beta", "checks": ["beta"]})
        sent.append(body)
        return fake_reply(body, first if name == "pool_review" else fake_second(original))

    client = Client(settings, tmp_path, sender=sender, now=lambda: NOW)
    service.probe(settings, client=client)
    report = service.execute(settings, DAY, run_id, client=client)
    assert report["status"] == "READY"
    assert sent == [request_body(opts, original), request_body(opts, original, first)]
    assert read_day(settings, DAY, NOW)[0]["status"] == "READY"
    fail.assert_not_called()
    directory = settings.paths.reports / "ai_screening" / DAY / report["screen_id"]
    assert json.loads((directory / "manifest.json").read_bytes())["schema_version"] == 2
    for name in ("top5.html", "top5.md"):
        text = (directory / name).read_text()
        assert text.count("财报核对") == text.count("公告核对") == 5
        assert "1.50 倍" in text and "MA20" in text and "公告覆盖未知" in text
    assert service.load_report(settings, DAY, run_id, report["screen_id"], NOW) == report
    (directory / "top5.html").write_text("changed")
    with pytest.raises(DataValidationError, match="SCREEN_REPORT_INVALID"):
        service.load_report(settings, DAY, run_id, report["screen_id"], NOW)
    payload = json.loads(path.read_text())
    del payload["screening_local_review"]["financial"][code]
    atomic_write_json(path, payload)
    seal_sources(tmp_path)
    with pytest.raises(DataValidationError, match="local review"):
        build_evidence(settings, DAY, run_id)


def test_invalid_optional_source_is_isolated(tmp_path, monkeypatch):
    codes = ("000001.SZ",)
    monkeypatch.setattr(local_review, "collect_financial", lambda *_: {codes[0]: "<script>"})
    monkeypatch.setattr(local_review, "collect_announcements", lambda *_: {codes[0]: "已核对"})
    result = local_review.freeze_review(tmp_path, tmp_path, DAY, codes)
    assert "未知" in result.financial[codes[0]]
    assert result.announcements[codes[0]] == "已核对"
    assert not Path(tmp_path, "runs").exists()
