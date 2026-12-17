"""Cross-file and closed-loop checks on the actual screening publication reader."""

import json
from pathlib import Path

import polars as pl
import pytest
from tests.screening_fixture import make_sources, seal_sources

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.orchestration.publication import validate_production_publication
from ashare_quant.research.screening.sources import load_sources
from ashare_quant.utils.manifest import atomic_write_json


def _load(root: Path):
    return load_sources(root / "reports", root / "runs", "20240102", "fixture_run")


def _path(root: Path, filename: str) -> Path:
    if filename == "run":
        return root / "runs" / "20240102" / "fixture_run" / "manifest.json"
    return root / "reports" / "20240102" / filename


@pytest.mark.parametrize("n", [0, 4, 5, 50])
def test_sources_match_full_pool_and_keep_both_times(tmp_path, n):
    make_sources(tmp_path, n)
    result = _load(tmp_path)
    assert result["cutoff"] == "2024-01-02T10:03:00+00:00"
    assert result["published_at"] == "2024-01-02T10:05:00+00:00"
    assert result["stocks"] == json.loads(_path(tmp_path, "decision.json").read_text())["stocks"]
    assert len(result["stocks"]) == n
    assert result["horizon"] == 5
    assert result["monitor_status"] == "success"
    assert {
        "manifest.json",
        "run_manifest.json",
        "immutable_closed_loop_manifest.json",
        "production_summary.json",
        "candidates_manifest.json",
        "predictions.parquet",
        "candidates.csv",
        "ranking.csv",
        "explanations.json",
        "decision.json",
        "research_summary.json",
    } <= result["source_hashes"].keys()
    if n:
        assert result["risk_flags"][f"{n:06d}.SZ"] == ["high_volatility"]
    if n == 50:
        assert result["stocks"][36]["candidate_rank"] == 37
        assert result["stocks"][36]["model_rank"] == 38
    later = tmp_path / "reports" / "20240103"
    later.mkdir()
    (later / "decision.json").write_text("unrelated future release")
    assert _load(tmp_path) == result


def test_replaced_publication_and_resealed_missing_candidate_37_both_fail(tmp_path):
    make_sources(tmp_path)
    path = _path(tmp_path, "decision.json")
    value = json.loads(path.read_text())
    value["stocks"].pop(36)
    atomic_write_json(path, value)
    with pytest.raises(DataValidationError, match="SHA256"):
        validate_production_publication(
            reports_root=tmp_path / "reports", runs_root=tmp_path / "runs", as_of="20240102"
        )
    with pytest.raises(DataValidationError, match="SHA256"):
        _load(tmp_path)
    seal_sources(tmp_path)
    summary = validate_production_publication(
        reports_root=tmp_path / "reports",
        runs_root=tmp_path / "runs",
        as_of="20240102",
        expected_run_id="fixture_run",
    )
    assert summary["candidate_count"] == 50
    with pytest.raises(DataValidationError, match="candidate keys"):
        _load(tmp_path)


@pytest.mark.parametrize(
    ("file", "change"),
    [
        ("decision.json", lambda d: d["stocks"][0].update(ts_code="600000.SH")),
        ("decision.json", lambda d: d["stocks"][0].update(ts_code="000002.SZ")),
        ("decision.json", lambda d: d["stocks"][0].update(prediction_score=0.5)),
        ("decision.json", lambda d: d["stocks"][0].update(candidate_rank=True)),
        ("decision.json", lambda d: d["stocks"][0].update(model_rank=1)),
        ("decision.json", lambda d: d["stocks"][0].pop("technical_state")),
        ("decision.json", lambda d: d["stocks"][0]["technical_state"].update(ma20_ratio=-0.5)),
        ("decision.json", lambda d: d["stocks"][0].update(signal_strength="weak")),
        ("decision.json", lambda d: d["stocks"][0].update(negative_contributions=[])),
        ("decision.json", lambda d: d.update(feature_hash="f" * 64)),
        ("explanations.json", lambda d: d["stocks"].pop()),
        ("explanations.json", lambda d: d.update(model_id="unknown")),
        ("explanations.json", lambda d: d.update(as_of="20240103")),
        ("research_summary.json", lambda d: d["risk_flags"][0].update(rank=1)),
        ("research_summary.json", lambda d: d["risk_flags"][0].update(ts_code="600000.SH")),
        ("research_summary.json", lambda d: d.update(candidate_count=1)),
        ("candidates_manifest.json", lambda d: d.update(config_hash="f" * 64)),
        (
            "candidates_manifest.json",
            lambda d: d["prediction_manifest"].update(feature_hash="f" * 64),
        ),
        ("production_summary.json", lambda d: d.update(completed_time="2024-01-02T11:00:00")),
        ("production_summary.json", lambda d: d.update(completed_time="2024-01-02T10:01:30+00:00")),
        ("production_summary.json", lambda d: d["top_candidates"].pop()),
        ("run", lambda d: d.update(skipped=True)),
        ("run", lambda d: d.update(end_time="2024-01-02T10:02:30+00:00")),
        ("run", lambda d: d.update(status="failed")),
    ],
)
def test_bad_publication_even_with_valid_producer_checksums(tmp_path, file, change):
    make_sources(tmp_path, 5)
    path = _path(tmp_path, file)
    value = json.loads(path.read_text())
    change(value)
    atomic_write_json(path, value)
    seal_sources(tmp_path)
    with pytest.raises(DataValidationError):
        _load(tmp_path)


@pytest.mark.parametrize(
    ("file", "column", "bad"),
    [
        ("predictions.parquet", "model_id", "another"),
        ("predictions.parquet", "prediction_score", float("nan")),
        ("predictions.parquet", "trade_date", "20240103"),
        ("ranking.csv", "rank", 3),
        ("candidates.csv", "rank", 3),
        ("candidates.csv", "prediction_score", 0.0),
        ("candidates.csv", "prediction_score", float("inf")),
    ],
)
def test_prediction_and_csv_disagreement(tmp_path, file, column, bad):
    make_sources(tmp_path, 5)
    path = _path(tmp_path, file)
    table = pl.read_parquet(path) if file.endswith(".parquet") else pl.read_csv(path)
    table = table.with_columns(pl.lit(bad).alias(column))
    if file.endswith(".parquet"):
        table.write_parquet(path)
    else:
        table.write_csv(path)
    seal_sources(tmp_path)
    with pytest.raises(DataValidationError):
        _load(tmp_path)


def test_monitor_status_and_optional_technical_value(tmp_path):
    make_sources(tmp_path, 5)
    path = _path(tmp_path, "run")
    run = json.loads(path.read_text())
    monitor = next(s for s in run["stages"] if s["name"] == "monitoring")
    monitor["result"]["metrics"]["component_status"] = "failed"
    atomic_write_json(path, run)
    path = _path(tmp_path, "decision.json")
    value = json.loads(path.read_text())
    value["stocks"][0]["technical_state"]["total_mv"] = None
    atomic_write_json(path, value)
    seal_sources(tmp_path)
    data = _load(tmp_path)
    assert data["monitor_status"] == "failed"
    assert data["stocks"][0]["technical_state"]["total_mv"] is None


def test_reject_redirected_or_ambiguous_sources(tmp_path):
    make_sources(tmp_path, 5)
    path = _path(tmp_path, "decision.json")
    moved = path.rename(tmp_path / "outside.json")
    path.symlink_to(moved)
    with pytest.raises(DataValidationError, match="redirected"):
        _load(tmp_path)
    moved.replace(path)
    other = tmp_path / "runs" / "20240103" / "fixture_run" / "manifest.json"
    other.parent.mkdir(parents=True)
    other.write_bytes(_path(tmp_path, "run").read_bytes())
    with pytest.raises(DataValidationError, match="ambiguous"):
        _load(tmp_path)


def test_run_id_is_not_a_glob_and_dates_are_real(tmp_path):
    make_sources(tmp_path, 5)
    for date, run in (
        ("20240230", "fixture_run"),
        ("20240102", "*"),
        ("20240102", "../fixture_run"),
    ):
        with pytest.raises(DataValidationError):
            load_sources(tmp_path / "reports", tmp_path / "runs", date, run)


def test_projection_digest_only_from_sealed_decision(tmp_path):
    make_sources(tmp_path, 5)
    assert _load(tmp_path)["supplement_digest"] is None
    path = _path(tmp_path, "decision.json")
    value = json.loads(path.read_text())
    value["screening_projection_sha256"] = "d" * 64
    atomic_write_json(path, value)
    with pytest.raises(DataValidationError, match="SHA256"):
        _load(tmp_path)
    seal_sources(tmp_path)
    assert _load(tmp_path)["supplement_digest"] == "d" * 64


def test_replacement_during_capture_fails(tmp_path, monkeypatch):
    from ashare_quant.research.screening import sources

    make_sources(tmp_path, 5)

    def replace(**kwargs):
        summary = validate_production_publication(**kwargs)
        _path(tmp_path, "decision.json").write_text("{}")
        return summary

    monkeypatch.setattr(sources, "validate_production_publication", replace)
    with pytest.raises(DataValidationError, match="changed during capture"):
        _load(tmp_path)


def test_invalid_closed_loop_time(tmp_path):
    make_sources(tmp_path, 5)
    for file in ("closed_loop_manifest.json", "closed_loop/fixture_run/manifest.json"):
        path = _path(tmp_path, file)
        contents = json.loads(path.read_text())
        contents["created_at"] = "2024-01-03T10:01:00+00:00"
        atomic_write_json(path, contents)
    with pytest.raises(DataValidationError, match="publication time"):
        _load(tmp_path)


def test_no_signal_before_the_close_even_when_all_times_are_ordered(tmp_path):
    make_sources(tmp_path, n=5)
    for name in ("run", "manifest.json", "candidates_manifest.json"):
        path = _path(tmp_path, name)
        path.write_text(
            path.read_text().replace("T10:00:", "T00:00:").replace("T10:01:", "T00:01:")
        )
    seal_sources(tmp_path)
    with pytest.raises(DataValidationError, match="predates"):
        _load(tmp_path)
