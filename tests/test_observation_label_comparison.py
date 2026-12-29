"""One authorized cohort, measured twice without replacing ordinary observations."""

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from tests.test_historical_labels import _json
from tests.test_historical_labels import case as case
from tests.test_observation_label_authorization import _decision, _issue
from tests.test_observation_label_authorization import market as market

from ashare_quant.cli import main
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.monitoring import observation_label_authorization as auth
from ashare_quant.monitoring import observation_label_comparison as comparison
from ashare_quant.monitoring.performance_observation.adjustment import ADJUSTMENT_CONFLICT
from ashare_quant.monitoring.performance_observation.storage import read_ordinary_observations
from ashare_quant.orchestration.lock import ProductionLockError, production_lock
from ashare_quant.utils.manifest import atomic_write_json, file_sha256


@pytest.fixture
def grant(market):
    receipt = _issue(market, _decision(market))
    return Path(receipt["artifact"]), receipt["manifest_sha256"]


def _publish(c, grant):
    return comparison.publish_comparison(c.cfg, c.config, c.pins, 60, *grant)


def _validate(c, path):
    comparison.validate_comparison(c.cfg, c.config, path, file_sha256(path / "manifest.json"))


def test_cli_isolated_comparison_and_archive(market, grant, monkeypatch, capsys, tmp_path):
    c = market
    monkeypatch.setattr("ashare_quant.cli.load_settings", lambda *_: c.cfg)
    c.raw.rename(tmp_path / "unavailable")
    parent, digest = grant
    before, _ = read_ordinary_observations(c.observed, settings=c.cfg, runs_root=c.cfg.paths.runs)
    cmd = ["--config", str(c.config), "monitor"]
    args = [
        *cmd,
        "label-revision-compare",
        "--as-of",
        c.pins.as_of,
        "--run-id",
        "run",
        "--horizon",
        "60",
        "--release-version",
        c.pins.release_version,
        "--receipt-sha256",
        c.pins.receipt_sha256,
        "--observation-manifest-sha256",
        c.pins.observation_manifest_sha256,
        "--authorization",
        str(parent),
        "--authorization-manifest-sha256",
        digest,
    ]
    capsys.readouterr()
    assert main(args) == 0
    receipt = json.loads(capsys.readouterr().out)
    output = Path(receipt["artifact"])
    assert output.parent == c.cfg.paths.reports / "research_observation_label_comparisons"
    assert _publish(c, grant) == output
    assert receipt["manifest_sha256"] == file_sha256(output / "manifest.json")
    identity = _json(output / "manifest.json")["logical_identity"]
    assert identity["authorization_manifest_sha256"] == digest
    assert identity["contract"] == "observation_label_comparison_v1"
    summary = _json(output / "summary.json")
    assert summary["prediction_keys"] == 4 and summary["recovered_keys"] == 2
    assert summary["prediction_securities"] == 2 and summary["recovered_securities"] == 1
    assert summary["rank_population_original"] == 1 and summary["rank_population_candidate"] == 2
    assert len(summary["models"]) == 2
    for key in ("execution", "observation_replacement", "training", "promotion"):
        assert summary[key + "_authorized"] is False
    full = pd.read_parquet(output / "cross_section.parquet")
    assert full.original_status.tolist() == [ADJUSTMENT_CONFLICT, "available"]
    assert full.candidate_status.eq("available").all()
    assert pd.isna(full.original_future_excess_ret.iloc[0])
    assert full.candidate_future_rank_pct.tolist() == [0.5, 1.0]
    assert pd.read_parquet(output / "prediction_links.parquet").observation_id.is_unique
    after, _ = read_ordinary_observations(c.observed, settings=c.cfg, runs_root=c.cfg.paths.runs)
    pd.testing.assert_frame_equal(before, after)
    assert file_sha256(parent / "manifest.json") == digest
    assert file_sha256(c.observed / "manifest.json") == c.pins.observation_manifest_sha256
    c.now += timedelta(days=1)
    assert main(args) == 2
    assert "outside maturity day" in capsys.readouterr().err
    assert (
        main(
            [
                *cmd,
                "label-revision-compare-validate",
                "--artifact",
                str(output),
                "--manifest-sha256",
                receipt["manifest_sha256"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["validation"] == "PASS"


def test_grant_scope_lock_and_expiry(market, grant):
    c = market
    with production_lock(c.cfg.paths.runs / ".production.lock"), pytest.raises(ProductionLockError):
        _publish(c, grant)
    with pytest.raises(DataValidationError):
        _publish(c, (grant[0], "0" * 64))
    with pytest.raises(DataValidationError):
        comparison.publish_comparison(c.cfg, c.config, c.pins, 5, *grant)
    with pytest.raises(DataValidationError):
        comparison.publish_comparison(c.cfg, c.config, replace(c.pins, run_id="other"), 60, *grant)
    c.now += timedelta(days=1)
    with pytest.raises(DataValidationError):
        _publish(c, grant)
    assert not (c.cfg.paths.reports / comparison.ROOT).exists()


@pytest.mark.parametrize("case", ["missing_exit"], indirect=True)
def test_missing_exit_remains_unavailable(market, grant):
    path = _publish(market, grant)
    row = pd.read_parquet(path / "cross_section.parquet").iloc[1]
    assert row.original_status == row.candidate_status == "missing_exit_price"
    assert pd.isna(row.candidate_future_excess_ret) and pd.isna(row.candidate_future_quantile)
    _validate(market, path)


@pytest.mark.parametrize(("case", "horizon"), [(5, 5), (10, 10), (20, 20)], indirect=["case"])
def test_newly_mature_short_horizons_recompute_ranks(market, horizon):
    c = market
    preview = auth.authorize(c.cfg, c.config, c.pins, horizon)
    decision = dict(
        preview_sha256=preview["preview_sha256"],
        decision=auth.APPROVAL,
        reviewed_by="fixture-operator",
        review_reason="Short synthetic cohort",
    )
    grant = auth.authorize(c.cfg, c.config, c.pins, horizon, decision=decision)
    path = comparison.publish_comparison(
        c.cfg, c.config, c.pins, horizon, Path(grant["artifact"]), grant["manifest_sha256"]
    )
    _validate(c, path)
    full = pd.read_parquet(path / "cross_section.parquet")
    assert full.horizon.eq(horizon).all() and full.exit_date.eq(c.pins.as_of).all()
    assert full.original_future_rank_pct.iloc[1] == 1.0
    assert full.candidate_future_rank_pct.tolist() == [1.0, 0.5]
    counts = _json(path / "summary.json")
    assert counts["changed_previously_available"]["future_excess_ret"] == 0
    assert counts["changed_previously_available"]["future_rank_pct"] == 1
    assert counts["recovered_keys"] == (3 if horizon == 5 else 2)


def test_midnight_during_readback_prevents_publication(market, grant, monkeypatch):
    real_check = comparison._Comparison.check

    def advance_clock(result, path):
        real_check(result, path)
        market.now += timedelta(days=1)

    monkeypatch.setattr(comparison._Comparison, "check", advance_clock)
    with pytest.raises(DataValidationError, match="outside maturity day"):
        _publish(market, grant)
    assert not list((market.cfg.paths.reports / comparison.ROOT).iterdir())


def test_unpredicted_security_stays_in_rank_population_and_original_is_replayed(case):
    directory = case.observed
    inputs = {p.stem: pd.read_parquet(p) for p in (directory / "sources").glob("*.parquet")}
    observed = pd.read_parquet(directory / "observation.parquet")
    keys = observed[observed.horizon.eq(60) & observed.ts_code.eq("000001.SZ")]
    inputs["labels"] = inputs["labels"].loc[inputs["labels"].ts_code.eq("000001.SZ")].copy()
    revised = inputs["adj_factor"].assign(adj_factor=1.0)
    tables, counts = comparison._tracks(case.cfg.labels, keys, inputs, revised)
    assert counts["prediction_securities"] == 1 and counts["rank_population_candidate"] == 2
    full = tables["cross_section.parquet"]
    assert full.prediction_key_count.tolist() == [2, 0]
    assert full.candidate_future_rank_pct.tolist() == [0.5, 1.0]
    with pytest.raises(DataValidationError, match="invalid keys"):
        comparison._tracks(case.cfg.labels, keys.iloc[:0], inputs, revised)
    with pytest.raises(DataValidationError, match="unresolved adjustment"):
        comparison._tracks(case.cfg.labels, keys, inputs, inputs["adj_factor"])
    inputs["labels"].loc[inputs["labels"].horizon.eq(60), "future_rank_pct"] = 0.9
    with pytest.raises(DataValidationError, match="original label reconstruction"):
        comparison._tracks(case.cfg.labels, keys, inputs, revised)


@pytest.mark.parametrize("bad", ["grant", "release", "observation", "child", "summary"])
def test_recursive_reconstruction(market, grant, bad):
    c = market
    path = _publish(c, grant)
    manifest = _json(path / "manifest.json")
    if bad == "grant":
        (grant[0] / "tail.parquet").write_bytes(b"bad")
    elif bad == "release":
        (c.release / "patch.parquet").write_bytes(b"bad")
    elif bad == "observation":
        (c.observed / "sources/labels.parquet").write_bytes(b"bad")
    else:
        if bad == "child":
            name = "cross_section.parquet"
            frame = pd.read_parquet(path / name)
            frame.loc[0, "candidate_future_excess_ret"] += 0.5
            frame.to_parquet(path / name, index=False)
        else:
            name = "summary.json"
            atomic_write_json(path / name, {**_json(path / name), "training_authorized": True})
        manifest["artifact_hashes"][name] = file_sha256(path / name)
        atomic_write_json(path / "manifest.json", manifest)
    with pytest.raises(DataValidationError):
        _validate(c, path)
