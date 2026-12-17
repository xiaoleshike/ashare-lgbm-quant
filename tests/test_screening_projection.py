"""The optional screening digest binds a candidate projection to decision.json."""

import json
import shutil
from unittest.mock import Mock

import pytest
from tests.screening_fixture import seal_sources
from tests.test_research_agent import AS_OF, research_agent_fixture
from tests.test_screening_enrichment import _write_day
from tests.test_screening_evidence import fixture_settings

from ashare_quant.config.settings import DecisionSupportSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.research.agent.collector import collect_artifacts
from ashare_quant.research.agent.context import build_research_context
from ashare_quant.research.decision_support import InvestmentDecisionSupport
from ashare_quant.research.screening import enrichment
from ashare_quant.research.screening.evidence import build_evidence
from ashare_quant.utils.manifest import atomic_write_json

DAY = "20240102"
KEY = "screening_projection_sha256"


def _inputs(tmp_path):
    settings = fixture_settings(tmp_path, 5)
    p = settings.paths
    keys = [dict(ts_code=f"{i:06d}.SZ", trade_date=DAY) for i in range(1, 6)]
    _write_day(
        p.processed_data,
        "features_daily",
        [
            dict(
                **key,
                gap_mean_1d=0.01,
                ma_ratio_20d=0.02,
                amount_ratio_20d=1.2,
                amihud_20d=1e-6,
                ret_5d=0.02,
                realized_vol_20d=0.03,
            )
            for key in keys
        ],
    )
    _write_day(
        p.parquet_store,
        "daily_basic",
        [dict(**key, turnover_rate=2.5, total_mv=200000.0, pb=1.1) for key in keys],
    )
    _write_day(p.parquet_store, "daily", [dict(**keys[0], close=20.1)])
    draft = tmp_path / "draft" / "reports"
    (draft / DAY).mkdir(parents=True)
    for name in ("predictions.parquet", "candidates.csv", "explanations.json"):
        shutil.copyfile(p.reports / DAY / name, draft / DAY / name)
    return settings, dict(
        raw_root=p.parquet_store,
        processed_root=p.processed_data,
        reports_root=draft,
        settings=DecisionSupportSettings(),
    )


def _seal_fixture(tmp_path, decision):
    # Assemble each synthetic receipt from draft outputs, never use the writer on a sealed day.
    for path in (decision.json_path, decision.markdown_path):
        shutil.copyfile(path, tmp_path / "reports" / DAY / path.name)
    seal_sources(tmp_path)


def test_freezes_only_requested_candidates_and_consumes_sealed_projection(tmp_path):
    settings, args = _inputs(tmp_path)
    raw = settings.paths.parquet_store
    prior = InvestmentDecisionSupport(**args).generate(DAY)
    original = json.loads(prior.json_path.read_text())
    markdown = prior.markdown_path.read_bytes()
    assert KEY not in original
    _seal_fixture(tmp_path, prior)
    old_batch = build_evidence(settings, DAY, "fixture_run")
    assert all("close" not in facts and "pb" not in facts for facts in old_batch.facts.values())

    sealed = InvestmentDecisionSupport(**args, freeze_screening=True).generate(DAY)
    current = json.loads(sealed.json_path.read_text())
    codes = tuple(stock["ts_code"] for stock in current["stocks"])
    extra = enrichment.enrich(raw, settings.paths.processed_data, DAY, codes)
    assert current.pop(KEY) == canonical_payload_hash(extra)
    assert current == original and sealed.markdown_path.read_bytes() == markdown
    _seal_fixture(tmp_path, sealed)
    batch = build_evidence(settings, DAY, "fixture_run")
    cid = next(cid for cid, code in batch.codes.items() if code == "000001.SZ")
    assert batch.facts[cid]["close"] == 20.1 and batch.facts[cid]["pb"] == 1.1
    assert not settings.paths.paper_trading.exists()

    quote = dict(ts_code="000001.SZ", trade_date=DAY, close=20.1)
    _write_day(
        raw,
        "daily",
        [
            quote,
            {**quote, "trade_date": "20240103", "close": 99.0},
            {**quote, "ts_code": "600000.SH", "close": 88.0},
        ],
    )
    assert build_evidence(settings, DAY, "fixture_run") == batch
    _write_day(raw, "daily", [{**quote, "close": 20.2}])
    with pytest.raises(DataValidationError, match="projection changed"):
        build_evidence(settings, DAY, "fixture_run")


def test_disabled_does_not_read_and_optional_failure_does_not_break_production(
    tmp_path,
    monkeypatch,
    caplog,
):
    settings, args = _inputs(tmp_path)
    enrich = Mock(side_effect=RuntimeError("private fixture content"))
    monkeypatch.setattr(enrichment, "enrich", enrich)
    original = InvestmentDecisionSupport(**args).generate(DAY).json_path.read_bytes()
    enrich.assert_not_called()
    optional = InvestmentDecisionSupport(**args, freeze_screening=True).generate(DAY)
    enrich.assert_called_once()
    assert optional.json_path.read_bytes() == original
    assert "SCREENING_PROJECTION_UNAVAILABLE" in caplog.text
    assert "private fixture content" not in caplog.text
    _seal_fixture(tmp_path, optional)
    assert build_evidence(settings, DAY, "fixture_run").facts


def test_legacy_agent_context_ignores_projection_metadata(tmp_path):
    reports, _ = research_agent_fixture(tmp_path)
    before = build_research_context(collect_artifacts(reports, AS_OF), top_candidates=20)
    path = reports / AS_OF / "decision.json"
    atomic_write_json(path, {**json.loads(path.read_text()), KEY: canonical_payload_hash({})})
    after = build_research_context(collect_artifacts(reports, AS_OF), top_candidates=20)
    assert after.candidates == before.candidates
