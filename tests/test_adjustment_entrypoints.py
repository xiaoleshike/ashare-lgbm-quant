"""Verify adjustment release admission across CLI, daily stages and readiness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ashare_quant import cli
from ashare_quant.features.builder import FeatureBuildResult
from ashare_quant.orchestration.lock import (
    configured_production_lock_path,
    detect_production_lock_owner,
    production_lock,
)
from ashare_quant.orchestration.production import ProductionDailyStageExecutor
from ashare_quant.utils.manifest import read_manifest
from test_freshness import AS_OF, freshness_fixture

DATES = ["--start-date", AS_OF, "--end-date", AS_OF]


def _config(tmp_path: Path) -> tuple[Path, Path]:
    cfg = tmp_path / "settings.yaml"
    paths = {
        "runs": str(tmp_path / "configured-runs"),
        "parquet_store": str(tmp_path / "raw"),
        "processed_data": str(tmp_path / "processed"),
        "paper_trading": str(tmp_path / "paper"),
        "reports": str(tmp_path / "reports"),
        "data_quality_logs": str(tmp_path / "quality"),
    }
    cfg.write_text(json.dumps({"paths": paths}))
    return cfg, configured_production_lock_path(Path(paths["runs"]))


@pytest.mark.parametrize(
    "command",
    [
        ["features", "--processed-root", "other", "build", *DATES],
        ["universe", "--output-root", "other", "build", *DATES],
        ["data", "--storage-root", "other", "init", "--dataset", "adj_factor", *DATES],
        ["data", "--storage-root", "other", "update", "--dataset", "adj_factor"],
        ["features", "adjustment-release", "--hold", "--expected-active", "none"],
    ],
)
def test_direct_input_commands_honor_writer_lock(tmp_path, monkeypatch, command):
    cfg, path = _config(tmp_path)
    monkeypatch.setattr(
        cli.DataIngestionService, "_get_client", lambda *_: pytest.fail("unexpected provider")
    )
    args = [str(tmp_path / "alternate") if part == "other" else part for part in command]
    with production_lock(path, command="fixture"):
        before = path.read_bytes()
        assert cli.main(["--config", str(cfg), *args]) == 3
        assert path.read_bytes() == before
    assert not (tmp_path / "alternate").exists()
    assert not (tmp_path / "processed").exists()


def test_daily_stages_share_one_lock_without_recursive_acquisition(tmp_path, monkeypatch):
    freshness_fixture(tmp_path)
    cfg, path = _config(tmp_path)
    stages = []

    def execute(args, settings):
        assert settings.paths.runs == path.parent
        owner = detect_production_lock_owner(path)
        assert owner is not None and "pipeline daily" in owner.command
        stages.append((args.command, getattr(args, args.command + "_command")))
        return 0

    for name in ("data", "universe", "features"):
        monkeypatch.setattr(cli, f"_run_{name}_command", execute)
    monkeypatch.setattr(
        cli, "execute_readiness_gate", lambda _, gate, day: cli.GateResult(gate, day, (), (), {})
    )
    assert cli.main(["--config", str(cfg), "pipeline", "daily", "--as-of", AS_OF]) == 0
    assert stages == [
        ("data", "update"),
        ("data", "validate"),
        ("universe", "build"),
        ("universe", "validate"),
        ("features", "build"),
        ("features", "validate"),
    ]
    assert detect_production_lock_owner(path) is None


@pytest.mark.parametrize("entrypoint", ["features", "production"])
def test_builder_proof_reaches_persisted_manifest_and_readiness(tmp_path, monkeypatch, entrypoint):
    service = freshness_fixture(tmp_path)
    cfg, path = _config(tmp_path)
    service.config_path = cfg
    proof = {"version": "a" * 64, "digest": "b" * 64}

    def built(_, start, end):
        assert start == end == AS_OF
        assert detect_production_lock_owner(path) is not None
        return FeatureBuildResult(start, end, 5, 5, 1, 2, 0.0, {}, adjustment=proof)

    monkeypatch.setattr(cli.FeatureBuilder, "build", built)
    if entrypoint == "features":
        assert cli.main(["--config", str(cfg), "features", "build", *DATES]) == 0
    else:
        executor = ProductionDailyStageExecutor(
            settings=service.settings,
            config_path=cfg,
            raw_store=service.raw_store,
            universe_store=service.universe_store,
            feature_store=service.feature_store,
        )
        with production_lock(path, command="fixture"):
            result = executor(("features", "build", *DATES))
            assert result.status == "success"
            assert result.metrics["artifact_manifest"]["feature_adjustment"] == proof
    manifest = read_manifest(service.feature_store.dataset_dir)
    assert manifest["feature_adjustment"] == proof
    assert "adj_factor" in manifest["source_fingerprints"]
    # An embedded proof is unusable without the release that issued it.
    gate = service.check_features(AS_OF)
    assert not gate.ready
    assert any("adjustment verification failed" in failure for failure in gate.hard_failures)
