"""Admission at the real locked writer, independent of scheduler selection."""

import json
from datetime import UTC, datetime

import pytest
from tests.test_production_pipeline import make_pipeline
from tests.test_production_scheduler import calendar_store, make_scheduler

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration.publication import validate_production_publication
from ashare_quant.utils.manifest import atomic_write_json

DAY = "20240105"


def published(root):
    pipeline, _ = make_pipeline(root, include_paper_trading=True)
    pipeline.monitoring = object()  # Synthetic soft failure; hard publication is still sealed.
    first = pipeline.run(DAY)
    assert first.status == "success"
    return first.run


def inventory(root):
    return {p: p.read_bytes() for p in (root / "reports").rglob("*") if p.is_file()}


@pytest.mark.parametrize("entry", ["direct", "explicit", "automatic", "disabled_skip"])
def test_existing_publication_never_reaches_update_or_frozen_orders(tmp_path, entry):
    published(tmp_path)
    before = inventory(tmp_path)
    pipeline, calls = make_pipeline(tmp_path, include_paper_trading=True, fail_paper_trading=True)
    pipeline.daily_executor = lambda *a: pytest.fail("updated data before admission")
    if entry == "direct":
        result = pipeline.run(DAY)
    else:
        scheduler = make_scheduler(
            tmp_path,
            calendar_store(tmp_path, (DAY,)),
            pipeline,
            now=datetime(2024, 1, 5, 12, tzinfo=UTC),
        )
        if entry == "disabled_skip":
            scheduler.settings.production.scheduler.skip_if_already_successful = False
        result = scheduler.run(DAY if entry == "explicit" else None)
    if entry == "automatic":
        assert result.status == "skipped" and result.skipped_reason == "already_successful"
    else:
        assert result.status == "failed" and "PUBLICATION_PROTECTED" in result.error_message
    assert calls == [] and inventory(tmp_path) == before


@pytest.mark.parametrize(
    "name",
    [
        "ranking.csv",
        "summary.json",
        "candidates.csv",
        "production_observation",
        "production_summary.json",
        "closed_loop",
    ],
)
def test_replaced_files_are_not_success_or_permission_to_rerun(tmp_path, name):
    run = published(tmp_path)
    root = tmp_path / "reports"
    folder = root / DAY
    if name == "closed_loop":
        path = folder / "closed_loop" / run.run_id / "manifest.json"
        data = json.loads(path.read_bytes())
        data["stages"][0]["metrics"]["changed"] = True
        atomic_write_json(path, data)
    else:
        path = (
            root / "production_observation" / f"{DAY}.json"
            if name == "production_observation"
            else folder / name
        )
        path.write_bytes(path.read_bytes() + b" ")
    before = inventory(tmp_path)
    with pytest.raises(DataValidationError, match="PUBLICATION_INTEGRITY_CONFLICT"):
        validate_production_publication(reports_root=root, runs_root=tmp_path / "runs", as_of=DAY)
    pipeline, calls = make_pipeline(tmp_path)
    result = make_scheduler(
        tmp_path,
        calendar_store(tmp_path, (DAY,)),
        pipeline,
        now=datetime(2024, 1, 5, 12, tzinfo=UTC),
    ).run(None)
    assert result.status == "failed" and "PUBLICATION_INTEGRITY_CONFLICT" in result.error_message
    assert calls == [] and inventory(tmp_path) == before


def test_partial_report_directory_cannot_be_reused(tmp_path):
    pipeline, calls = make_pipeline(tmp_path)
    folder = tmp_path / "reports" / DAY
    folder.mkdir(parents=True)
    (folder / "ranking.csv").write_bytes(b"previous")
    result = pipeline.run(DAY)
    assert result.status == "failed" and "PUBLICATION_INCOMPLETE" in result.error_message
    assert calls == [] and (folder / "ranking.csv").read_bytes() == b"previous"


def test_missing_entire_tree_is_not_a_clean_retry_after_success(tmp_path):
    published(tmp_path)
    (tmp_path / "reports").rename(tmp_path / "archived")
    pipeline, calls = make_pipeline(tmp_path)
    result = pipeline.run(DAY)
    assert result.status == "failed" and "PUBLICATION_INCOMPLETE" in result.error_message
    assert calls == []


def test_missing_projection_cannot_downgrade_to_legacy(tmp_path):
    published(tmp_path)
    (tmp_path / "reports" / DAY / "closed_loop_manifest.json").unlink()
    with pytest.raises(DataValidationError, match="PUBLICATION_INCOMPLETE"):
        validate_production_publication(
            reports_root=tmp_path / "reports", runs_root=tmp_path / "runs", as_of=DAY
        )
