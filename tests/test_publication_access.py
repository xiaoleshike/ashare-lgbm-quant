"""Closed publications cannot be bypassed via independent readers or writers."""

import json

import pytest
from tests.test_candidate_selector import candidate_fixture
from tests.test_daily_research_report import report_fixture
from tests.test_decision_support import decision_fixture
from tests.test_explainability import explainability_fixture
from tests.test_model_inference import inference_fixture
from tests.test_paper_trading import paper_fixture
from tests.test_production_pipeline import FakeMonitoringService, FakePaperTrading, make_pipeline
from tests.test_publication_protection import DAY, inventory, published
from tests.test_research_agent import agent_service

from ashare_quant.cli import main
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.production_observation import ProductionObservationRecorder
from ashare_quant.monitoring.validation import validate_monitoring_sources
from ashare_quant.orchestration.lock import production_lock
from ashare_quant.orchestration.publication_access import (
    dated_operation,
    require_paper_source,
    require_report_source,
)


@pytest.mark.parametrize(
    "stage", ["predict", "candidates", "report", "explain", "decision", "observation"]
)
def test_standalone_services_stop_before_processing_sealed_reports(tmp_path, stage):
    setup = tmp_path / "service"
    setup.mkdir()
    service, method = {
        "predict": lambda: (inference_fixture(setup)[0], "predict"),
        "candidates": lambda: (candidate_fixture(setup), "select"),
        "report": lambda: (report_fixture(setup), "generate"),
        "explain": lambda: (explainability_fixture(setup)[0], "explain"),
        "decision": lambda: (decision_fixture(setup)[0], "generate"),
        "observation": lambda: (ProductionObservationRecorder(setup), "record"),
    }[stage]()
    published(tmp_path)
    service.reports_root = tmp_path / "reports"
    before = inventory(tmp_path)
    with pytest.raises(DataValidationError, match="PUBLICATION_PROTECTED"):
        getattr(service, method)(DAY)
    assert before == inventory(tmp_path)


def test_independent_monitor_rejects_mixed_snapshot_before_data_loading(tmp_path):
    published(tmp_path)
    (tmp_path / "reports" / DAY / "ranking.csv").write_bytes(b"replacement")
    with pytest.raises(DataValidationError, match="PUBLICATION_INTEGRITY_CONFLICT"):
        validate_monitoring_sources(
            as_of=DAY,
            reports_root=tmp_path / "reports",
            config_path=tmp_path / "config.yaml",
            include_historical_drift=False,
        )


def test_research_validation_checks_publication_before_collecting(tmp_path):
    published(tmp_path)
    root = tmp_path / "reports"
    (root / DAY / "ranking.csv").write_bytes(b"replacement")
    result = agent_service(root, tmp_path / "config.yaml").validate(DAY)
    assert not result.valid and "PUBLICATION_INTEGRITY_CONFLICT" in result.error


def test_paper_execute_cannot_reopen_already_published_paper_day(tmp_path, monkeypatch):
    service = paper_fixture(tmp_path)
    published(tmp_path)
    monkeypatch.setattr(service, "init", lambda: pytest.fail("touched Paper before admission"))
    with pytest.raises(DataValidationError, match="PUBLICATION_PROTECTED"):
        service.execute(DAY)


@pytest.mark.parametrize("method", ["run_daily", "rebalance", "report"])
def test_paper_mixed_generation_never_initializes_or_executes(tmp_path, method, monkeypatch):
    service = paper_fixture(tmp_path)
    service.settings.paths.runs = tmp_path / "runs"
    published(tmp_path)
    (tmp_path / "reports" / DAY / "candidates.csv").write_bytes(b"other")
    monkeypatch.setattr(service, "init", lambda: pytest.fail("initialized before integrity check"))
    monkeypatch.setattr(
        service, "execute", lambda *_: pytest.fail("executed before integrity check")
    )
    with pytest.raises(DataValidationError, match="PUBLICATION_INTEGRITY_CONFLICT"):
        getattr(service, method)(DAY)


def test_candidate_publication_has_separate_summary(tmp_path):
    selector = candidate_fixture(tmp_path)
    folder = tmp_path / "reports" / "20240110"
    before = (folder / "summary.json").read_bytes()
    selector.select("20240110")
    assert (folder / "summary.json").read_bytes() == before
    assert json.loads((folder / "candidates_summary.json").read_bytes())["candidate_count"] == 2


def test_overridden_output_cannot_redirect_lock(tmp_path, capsys):
    config = tmp_path / "isolated.yaml"
    config.write_text(json.dumps({"paths": {"runs": str(tmp_path / "lock")}}))
    output = tmp_path / "elsewhere"
    with production_lock(tmp_path / "lock" / ".production.lock"):
        assert (
            main(
                [
                    "--config",
                    str(config),
                    "models",
                    "--reports-root",
                    str(output),
                    "observation-log",
                    "--as-of",
                    DAY,
                ]
            )
            == 3
        )
    assert "blocked" in capsys.readouterr().err and not output.exists()


def test_single_writer_scope_permits_only_current_stage_and_pending_summary(tmp_path):
    pipeline, calls = make_pipeline(tmp_path, include_paper_trading=True)
    checked = []

    class Paper(FakePaperTrading):
        @dated_operation("paper_daily")
        def run_daily(self, as_of, *, production_summary_path):
            with pytest.raises(DataValidationError, match="OWNER_MISMATCH"):
                require_paper_source(
                    self.reports_root, as_of, self.reports_root / as_of / "anything"
                )
            with pytest.raises(DataValidationError, match="wrong pipeline stage"):
                ProductionObservationRecorder(self.reports_root).record(as_of)
            require_paper_source(self.reports_root, as_of, production_summary_path)
            checked.append("paper")
            return super().run_daily(as_of, production_summary_path=production_summary_path)

    class Monitor(FakeMonitoringService):
        @dated_operation("monitor")
        def run(self, as_of):
            require_report_source(self.reports_root, as_of)
            checked.append("monitor")
            return super().run(as_of)

    pipeline.paper_trading = Paper(tmp_path / "reports", calls)
    pipeline.monitoring = Monitor(tmp_path / "reports")
    result = pipeline.run(DAY)
    assert result.status == "success" and checked == ["paper", "monitor"]
    with pytest.raises(DataValidationError, match="PUBLICATION_PROTECTED"):
        pipeline.monitoring.run(DAY)


@pytest.mark.parametrize("filename", ["candidate.csv", "candidates_summary.json"])
def test_new_candidate_files_are_mandatory_sealed_inputs(tmp_path, filename):
    published(tmp_path)
    (tmp_path / "reports" / DAY / filename).write_text("other")
    with pytest.raises(DataValidationError, match="SHA256"):
        require_report_source(tmp_path / "reports", DAY)


def test_partial_paper_output_is_not_a_fresh_draft(tmp_path):
    root = tmp_path / "reports"
    paper = root / "paper_trading_daily" / DAY
    paper.mkdir(parents=True)
    (paper / "summary.json").write_text("{}")
    with pytest.raises(DataValidationError, match="PUBLICATION_INCOMPLETE"):
        ProductionObservationRecorder(root).record(DAY)


@pytest.mark.parametrize(
    "subdir", ["production_observation", "paper_trading_daily", "model_monitor", "research_agent"]
)
def test_redirected_dated_publication_stops_before_first_stage(tmp_path, subdir):
    pipeline, calls = make_pipeline(tmp_path)
    root = tmp_path / "reports"
    root.mkdir(exist_ok=True)
    (root / subdir).symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    result = pipeline.run(DAY)
    assert result.status == "failed" and "redirected" in result.error_message
    assert not calls
    with pytest.raises(DataValidationError, match="redirected"):
        ProductionObservationRecorder(root).record(DAY)
    assert not (tmp_path / "elsewhere").exists()
