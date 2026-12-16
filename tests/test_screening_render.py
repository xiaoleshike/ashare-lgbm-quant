"""The selected five remain a separate, reproducible and escaped projection."""

import json
from argparse import Namespace

import pytest
from scripts.reports.render_daily_research_report import screening_html
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_evidence import fixture_settings

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.research.screening import service
from ashare_quant.research.screening.contract import LABELS
from ashare_quant.research.screening.evidence import build_evidence
from ashare_quant.research.screening.render import html_section, markdown


def _report(tmp_path, n=50):
    batch = build_evidence(fixture_settings(tmp_path, n), "20240102", "fixture_run")
    return dict(
        screen_id="screen_fixture",
        status="READY" if n >= 5 else "INSUFFICIENT",
        completed_at="2024-01-02T18:20:00+08:00",
        batch=batch.model_dump(mode="json"),
        reviews=fake_first(batch)["reviews"] if n >= 5 else [],
        picks=fake_second(batch)["picks"] if n >= 5 else [],
        micro_usd=1200000,
    )


def test_render_full_pool_and_fifth_comparison(tmp_path):
    report = _report(tmp_path)
    body = markdown(report)
    assert body == markdown(json.loads(json.dumps(report, sort_keys=True)))
    assert "| 5 | 000005.SZ | 000037.SZ | 37 | 调入 |" in body
    for text in (body, html_section(report)):
        assert "首轮覆盖 50/50 只" in text
        assert "入场参考 20240103" in text and "H5 复核日 20240110" in text
        assert "调入 000037.SZ" in text and "调出 000005.SZ" in text
        assert "首位备选 000005.SZ" in text
        assert "公告风险待核实" in text and "不自动下单" in text
        assert "1.6 倍" in text and "1.2 倍" in text
        assert "1.200000 美元" in text
        assert LABELS["confirm_activity"] in text and LABELS["horizon"] in text
        for ref in report["picks"][-1]["evidence_ids"]:
            assert ref in text
        for key in ("cutoff", "expires_at", "monitor_status", "run_id"):
            assert report["batch"][key] in text


def test_expired_preserves_history_without_trade_plan(tmp_path):
    report = _report(tmp_path, 5)
    report["status"] = "EXPIRED"
    for text in (markdown(report), html_section(report)):
        assert "仅供复盘" in text and "全部保留" in text
        assert "首位备选" not in text
        assert "次日观察" not in text and "放弃条件" not in text


@pytest.mark.parametrize("count", [0, 4])
def test_short_pool_never_filled_from_baseline(tmp_path, count):
    report = _report(tmp_path, count)
    for text in (markdown(report), html_section(report)):
        assert "合格候选不足五只" in text and "入选依据" not in text
        assert ("000001.SZ" in text) == bool(count)
        assert "调出" not in text


def test_review_exclusions_not_confused_with_generation_failure(tmp_path):
    report = _report(tmp_path, 5)
    report.update(status="INSUFFICIENT", picks=[])
    with pytest.raises(DataValidationError):
        html_section(report)
    report["reviews"][0].update(disposition="exclude", reason_codes=["risk"])
    assert "合格 4 只" in html_section(report)
    report["reviews"].pop()
    with pytest.raises(DataValidationError):
        markdown(report)


def test_markup_cannot_become_active_content(tmp_path):
    report = _report(tmp_path, 5)
    report["screen_id"] = '<img src=x onerror="oops">[open](unsafe)'
    report["batch"]["monitor_status"] = "</p><script>alert(1)</script>"
    for text in (markdown(report), html_section(report)):
        assert "<img" not in text and "<script>" not in text
        assert "&lt;img" in text and "&lt;script&gt;" in text
    assert "[open](unsafe)" not in markdown(report)


def test_standalone_script_binds_root_and_displayed_files(tmp_path, monkeypatch, capsys):
    report = _report(tmp_path, 5)
    root = tmp_path / "reports"
    config = tmp_path / "settings.yaml"
    config.write_text(json.dumps({"paths": {"reports": str(root)}}))
    args = Namespace(
        reports_root=tmp_path,
        as_of="20240102",
        production_run_id="fixture_run",
        screen_id="screen_fixture",
        config=config,
    )
    calls = []

    def load(settings, as_of, run, identity):
        calls.append((as_of, run, identity))
        return report

    monkeypatch.setattr(service, "load_report", load)
    hashes = {
        name: report["batch"]["source_hashes"][name]
        for name in ("research_summary.json", "candidates.csv")
    }
    assert "展示失败" in screening_html(args, hashes)
    assert not calls
    args.reports_root = root
    assert "入选依据" in screening_html(args, hashes)
    assert calls == [("20240102", "fixture_run", "screen_fixture")]
    hashes["candidates.csv"] = "a" * 64
    assert "展示失败" in screening_html(args, hashes)
    assert "GPT screening unavailable" in capsys.readouterr().err
