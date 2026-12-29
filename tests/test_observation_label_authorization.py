"""Synthetic closed-loop, real observation replay and isolated label permits."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from tests.shadow_receipts import certify
from tests.test_adjustment_guard import _sealed
from tests.test_historical_labels import _json
from tests.test_historical_labels import case as case

from ashare_quant.cli import main
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features import adjustments as adj
from ashare_quant.monitoring import observation_label_authorization as auth
from ashare_quant.monitoring.performance_observation.storage import (
    TimingLedger,
    observation_source_identity,
    read_observation_artifact,
)
from ashare_quant.orchestration.lock import ProductionLockError, production_lock
from ashare_quant.orchestration.publication_seal import DAILY_REPORTS
from ashare_quant.utils.manifest import atomic_write_json, file_sha256


def _seal_loop(c):
    body = {k: v for k, v in c.loop.items() if k not in {"created_at", "closed_loop_id"}}
    c.loop["closed_loop_id"] = "closed_loop_" + adj.digest(body)[:24]
    atomic_write_json(c.receipt, c.loop)
    atomic_write_json(c.cfg.paths.reports / c.pins.as_of / "closed_loop_manifest.json", c.loop)
    c.pins = replace(c.pins, receipt_sha256=file_sha256(c.receipt))
    c.run["stages"] = [
        dict(name=s["name"], status=s["status"], result=s) for s in c.loop["stages"]
    ] + [
        dict(
            name="publish_closed_loop_manifest",
            status="success",
            result=dict(
                metrics=dict(closed_loop_id=c.loop["closed_loop_id"]),
                artifact_paths=[str(c.receipt)],
            ),
        )
    ]
    atomic_write_json(c.run_path, c.run)


@pytest.fixture
def market(case, monkeypatch):
    c = case
    day = c.pins.as_of
    c.now = datetime.fromisoformat(day + "T21:00:00+08:00")
    monkeypatch.setattr(auth, "_now", lambda: c.now)
    frame, m = read_observation_artifact(c.observed)
    report = c.cfg.paths.reports
    # Give the synthetic Shadow real, independently replayable on-time receipts.
    m["shadow_prediction_hashes"] = certify(report, frame, [])["shadow_prediction_hashes"]
    for model in m["model_lineage"]:
        for signal in model["signals"].values():
            signal["source_sha256"] = m["shadow_prediction_hashes"][signal["source_key"]]
    m.pop("shadow_timing", None)
    m["shadow_timing"] = TimingLedger(report, c.cfg.paths.runs).audit(frame, m)
    m["metrics_summary"]["timing_hash"] = m["shadow_timing"]["timing_hash"]
    m["source_identity_hash"] = observation_source_identity(m)
    m["generated_at"] = day + "T20:10:00+08:00"
    observation = c.observed / "manifest.json"
    atomic_write_json(observation, m)
    c.pins = replace(c.pins, observation_manifest_sha256=file_sha256(observation))
    # End the revision two sessions before maturity. The first tail day must
    # be checked independently even though it is neither endpoint.
    parent = pd.read_parquet(c.release / "parent.parquet")
    tail_day = parent.trade_date.max()
    parent = parent[parent.trade_date < tail_day]
    through = parent.trade_date.max()
    patch = pd.read_parquet(c.release / "patch.parquet")
    patch = patch[patch.trade_date <= through]
    patch.to_parquet(c.release / "patch.parquet", index=False)
    parent.to_parquet(c.release / "parent.parquet", index=False)
    sessions = adj.session_hashes(parent)
    atomic_write_json(c.release / "evidence.json", {"sessions": list(sessions)})
    candidate = _json(c.release / "candidate.json")
    candidate.pop("digest")
    candidate.update(
        end_date=through,
        row_count=len(patch),
        original_keys=len(parent),
        quoted_rows=len(parent),
        selected_codes=["000001.SZ"],
        changed_rows=1,
        old_breaks=2,
        new_breaks=0,
        files={n: file_sha256(c.release / n) for n in ("patch.parquet", "evidence.json")},
    )
    candidate = _sealed(candidate)
    atomic_write_json(c.release / "candidate.json", candidate)
    meta = _json(c.release / "manifest.json")
    meta.pop("digest")
    meta.update(
        candidate=candidate["digest"],
        through=through,
        effective_from=tail_day,
        sessions=sessions,
        files={n: file_sha256(c.release / n) for n in meta["files"]},
    )
    meta = _sealed(meta)
    atomic_write_json(c.release / "manifest.json", meta)
    c.release = c.release.rename(c.release.with_name(meta["digest"]))
    c.pins = replace(c.pins, release_version=meta["digest"])
    for name in ("daily", "adj_factor"):
        files = sorted((c.raw / name).rglob("*.parquet"))
        if len(files) == 1:
            continue  # The complete short cohort already fits in the first partition.
        all_rows = pd.concat([pd.read_parquet(f) for f in files])
        all_rows[all_rows.trade_date < tail_day].to_parquet(files[0], index=False)
        all_rows[all_rows.trade_date >= tail_day].to_parquet(files[-1], index=False)
    daily, factors = (
        pd.read_parquet(c.observed / "sources" / (k + ".parquet")) for k in ("daily", "adj_factor")
    )
    c.tail = adj.source_rows(
        daily[daily.trade_date >= tail_day],
        factors[factors.trade_date >= tail_day],
        [tail_day, day],
    )
    c.loop = _json(c.receipt)
    c.loop.update(
        schema_version=1,
        artifact_name="production_closed_loop_manifest",
        production_run_id="run",
        as_of=day,
        manifest_written_last=True,
        created_at=day + "T20:30:00+08:00",
    )
    c.loop["stages"].append(
        dict(
            name="performance_observation",
            status="success",
            metrics={},
            artifact_paths=[str(observation)],
            artifact_hashes={str(observation): file_sha256(observation)},
        )
    )
    c.loop["stages"][0]["artifact_paths"] = []
    c.feature = c.loop["stages"][0]["metrics"]["artifact_manifest"]
    c.feature["feature_adjustment"] = _sealed(
        dict(
            start=day,
            end=day,
            version=c.pins.release_version,
            mapping_hash=meta["mapping_hash"],
            effective_from=tail_day,
            history_start=meta["start"],
            probed=[through, tail_day, day],
            observed=adj.session_hashes(c.tail),
            source_digest=adj.digest({**sessions, **adj.session_hashes(c.tail)}),
        )
    )
    files = {
        stage: [str(report / day / name) for name in group]
        for stage, group in DAILY_REPORTS.items()
    }
    for group in DAILY_REPORTS.values():
        for name in group:
            (report / day / name).write_bytes(b"synthetic")
    atomic_write_json(
        report / day / "production_summary.json",
        dict(
            artifact_name="production_daily_summary",
            as_of=day,
            run_id="run",
            artifacts=[f for group in files.values() for f in group],
            observation_log_path=str(observation),
        ),
    )
    for stage, paths in files.items():
        c.loop["stages"].append(
            dict(
                name=stage,
                status="success",
                metrics={},
                artifact_paths=paths,
                artifact_hashes={f: file_sha256(Path(f)) for f in paths},
            )
        )
    c.run_path = c.cfg.paths.runs / day / "run/manifest.json"
    c.run = dict(
        run_id="run",
        production_run_id="run",
        as_of=day,
        status="success",
        pipeline_type="production_daily",
        end_time=day + "T20:31:00+08:00",
        resolved_as_of=day,
    )
    _seal_loop(c)
    return c


def _preview(c, horizon=60):
    return auth.authorize(c.cfg, c.config, c.pins, horizon)


def _decision(c):
    return dict(
        preview_sha256=_preview(c)["preview_sha256"],
        decision="AUTHORIZE_ISOLATED_LABEL_COMPARISON",
        reviewed_by="fixture-operator",
        review_reason="Synthetic single session scope",
    )


def _issue(c, decision):
    return auth.authorize(c.cfg, c.config, c.pins, 60, decision=decision)


def _validate(c, path):
    return auth.validate_authorization(c.cfg, c.config, path, file_sha256(path / "manifest.json"))


def test_cli_preview_issue_and_offline_reconstruction(market, monkeypatch, capsys, tmp_path):
    c = market
    monkeypatch.setattr("ashare_quant.cli.load_settings", lambda *_: c.cfg)
    args = ["--config", str(c.config), "monitor"]
    cmd = [
        *args,
        "label-revision-authorization",
        "--as-of",
        c.pins.as_of,
        "--horizon",
        "60",
        "--run-id",
        "run",
        "--release-version",
        c.pins.release_version,
        "--receipt-sha256",
        c.pins.receipt_sha256,
        "--observation-manifest-sha256",
        c.pins.observation_manifest_sha256,
    ]
    capsys.readouterr()
    assert main(cmd) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["status"] == "PREVIEW" and preview["review_template"]["decision"] is None
    assert not (c.cfg.paths.reports / auth.ROOT).exists()
    decision = _decision(c)
    file = tmp_path / "decision.json"
    file.write_text('{"decision":"REJECT",' + json.dumps(decision)[1:])
    assert main([*cmd, "--decision", str(file)]) == 2
    assert "duplicate JSON key" in capsys.readouterr().err
    assert not (c.cfg.paths.reports / auth.ROOT).exists()
    atomic_write_json(file, decision)
    assert main([*cmd, "--decision", str(file)]) == 0
    issued = json.loads(capsys.readouterr().out)
    assert issued == _issue(c, decision)
    assert issued["status"] == "AUTHORIZED_ISOLATED_COMPARISON_ONLY"
    path = c.cfg.paths.reports / issued["artifact"]
    assert len(pd.read_parquet(path / "tail.parquet")) == 4
    assert not (path / "labels.parquet").exists()
    scope = auth.require_authorization(c.cfg, c.config, c.pins, 60, path, issued["manifest_sha256"])
    assert scope["prediction_keys"] == 4 and len(scope["tail_sessions"]) == 2
    assert not any(
        scope[k]
        for k in (
            "execution_authorized",
            "training_authorized",
            "observation_replacement_authorized",
        )
    )
    with pytest.raises(DataValidationError):
        auth.require_authorization(c.cfg, c.config, c.pins, 5, path, issued["manifest_sha256"])
    with pytest.raises(DataValidationError):
        _issue(c, {**decision, "review_reason": "different"})
    c.raw.rename(tmp_path / "offline")
    c.now += timedelta(days=1)
    assert (
        main(
            [
                *args,
                "label-revision-authorization-validate",
                "--artifact",
                str(path),
                "--manifest-sha256",
                issued["manifest_sha256"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["validation"] == "PASS"
    with pytest.raises(DataValidationError):
        auth.require_authorization(c.cfg, c.config, c.pins, 60, path, issued["manifest_sha256"])
    assert file_sha256(c.observed / "manifest.json") == c.pins.observation_manifest_sha256


def test_mandatory_review_scope_and_lock(market):
    c = market
    d = _decision(c)
    for invalid in (
        {"decision": "APPROVE_AS_EVIDENCE"},
        {"preview_sha256": "1" * 64},
        {"reviewed_by": " "},
        {"review_reason": "\t"},
        {"as_of": c.pins.as_of},
    ):
        with pytest.raises(DataValidationError):
            _issue(c, {**d, **invalid})
    with production_lock(c.cfg.paths.runs / ".production.lock"), pytest.raises(ProductionLockError):
        _issue(c, d)
    with pytest.raises(DataValidationError):
        _preview(c, 5)  # old H5 cohort, not newly mature
    c.now -= timedelta(hours=1)
    with pytest.raises(DataValidationError):
        _issue(c, d)
    c.now += timedelta(days=1)
    with pytest.raises(DataValidationError):
        _preview(c)


@pytest.mark.parametrize(
    "bad",
    ["tail_gap", "emergency", "failed_stage", "unbound", "observation", "mapping", "late", "proof"],
)
def test_refuse_incompatible_sources(market, bad):
    c = market
    proof = c.feature["feature_adjustment"]
    if bad == "tail_gap":
        proof["observed"].pop(min(proof["observed"]))
    elif bad == "emergency":
        proof["close_permit"] = "0" * 64
    elif bad == "failed_stage":
        c.loop["stages"][1]["status"] = "warning"
    elif bad == "unbound":
        c.loop["stages"][1]["artifact_hashes"] = {}
    elif bad == "mapping":
        proof["mapping_hash"] = "a" * 64
    elif bad == "observation":
        (c.observed / "sources/adj_factor.parquet").write_bytes(b"tamper")
    elif bad == "late":
        m = _json(c.observed / "manifest.json")
        m["shadow_timing"]["records"][0]["status"] = "LATE"
        atomic_write_json(c.observed / "manifest.json", m)
        c.pins = replace(
            c.pins, observation_manifest_sha256=file_sha256(c.observed / "manifest.json")
        )
        c.loop["stages"][1]["artifact_hashes"] = {
            str(c.observed / "manifest.json"): c.pins.observation_manifest_sha256
        }
    else:
        proof["source_digest"] = "0" * 64
    proof.pop("digest")
    c.feature["feature_adjustment"] = _sealed(proof)
    _seal_loop(c)
    with pytest.raises(DataValidationError):
        _preview(c)


@pytest.mark.parametrize("bad", ["tail", "scope", "producer", "review", "release", "sealed_report"])
def test_tampered_authorization(market, bad):
    c = market
    out = _issue(c, _decision(c))
    path = c.cfg.paths.reports / out["artifact"]
    m = _json(path / "manifest.json")
    if bad == "tail":
        c.tail.iloc[1:].to_parquet(path / "tail.parquet", index=False)
    elif bad == "scope":
        atomic_write_json(
            path / "scope.json", {**_json(path / "scope.json"), "training_authorized": True}
        )
    elif bad == "producer":
        m["logical_identity"]["producer_sha256"] = "0" * 64
        # Recompute even the artifact identity so the producer gate itself is exercised.
        from ashare_quant.backtest.continuous_source import payload_hash

        m["artifact_id"] = auth.KIND + "_" + payload_hash(m["logical_identity"])[:24]
        path = path.rename(path.with_name(m["artifact_id"]))
    elif bad == "release":
        (c.release / "patch.parquet").write_bytes(b"tampered")
    elif bad == "sealed_report":
        (c.cfg.paths.reports / c.pins.as_of / "ranking.csv").write_bytes(b"tampered")
    else:
        atomic_write_json(
            path / "decision.json", {**_json(path / "decision.json"), "reviewed_by": "other"}
        )
    m["artifact_hashes"] = {k: file_sha256(path / k) for k in m["artifact_hashes"]}
    atomic_write_json(path / "manifest.json", m)
    with pytest.raises(DataValidationError):
        _validate(c, path)
