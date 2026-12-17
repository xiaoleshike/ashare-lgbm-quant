"""Offline consumer regressions for immutable shadow sources after production reruns."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pandas as pd
import pytest
from tests.test_performance_observation import (
    PRODUCTION_RUN_ID,
    SIGNAL_DATE,
    UNIVERSE_HASH,
    _shadow_predictions,
    observation_fixture,
)

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import (
    file_sha256,
    logical_prediction_hash,
    publish_shadow_bundle,
)
from ashare_quant.monitoring.performance_observation.validation import load_shadow_sources
from ashare_quant.orchestration.publication import (
    REQUIRED_REPORT_ARTIFACTS,
    validate_production_publication,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("network is forbidden")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket, "create_connection", reject)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _fixture(tmp_path, *, rerun=True):
    reports = tmp_path / "reports"
    runs = tmp_path / "runs"
    directory = reports / "shadow_predictions" / SIGNAL_DATE
    rows = _shadow_predictions()
    rows["native_horizon"] = rows["native_horizon"].astype("Int64")
    digest = logical_prediction_hash(rows)
    rows["prediction_hash"] = digest
    manifest = publish_shadow_bundle(
        output_dir=directory,
        predictions=rows,
        manifest_without_file_hash={
            "schema_version": 1,
            "artifact_name": "shadow_prediction_bundle",
            "production_run_id": PRODUCTION_RUN_ID,
            "shadow_run_id": "shadow-run",
            "as_of": SIGNAL_DATE,
            "prediction_hash": digest,
            "feature_hash": "feature-hash",
            "universe_hash": UNIVERSE_HASH,
            "prediction_rows": len(rows),
            "models": [
                {
                    "model_id": model,
                    "model_role": role,
                    "access_policy": "prospective_production",
                    **(
                        {
                            "source_models": [f"challenger-h{h}" for h in (5, 10, 20, 60)],
                            "fusion_method": "percentile_mean",
                        }
                        if role == "multi_horizon_ensemble"
                        else {}
                    ),
                }
                for model, role in rows[["model_id", "model_role"]]
                .drop_duplicates()
                .itertuples(index=False, name=None)
            ],
        },
    )
    original = runs / "20240106" / PRODUCTION_RUN_ID / "manifest.json"
    paths = [str(directory / name) for name in ("manifest.json", "predictions.parquet")]
    _write(
        original,
        {
            "schema_version": 1,
            "pipeline_type": "production_daily",
            "status": "success",
            "run_id": PRODUCTION_RUN_ID,
            "production_run_id": PRODUCTION_RUN_ID,
            "as_of": SIGNAL_DATE,
            "resolved_as_of": SIGNAL_DATE,
            "shadow_run_id": "shadow-run",
            "stages": [
                {
                    "name": "shadow_prediction",
                    "status": "success",
                    "result": {
                        "name": "shadow_prediction",
                        "status": "success",
                        "artifact_paths": paths,
                        "artifact_hashes": {p: file_sha256(Path(p)) for p in paths},
                        "metrics": {"shadow_run_id": "shadow-run", "prediction_rows": len(rows)},
                    },
                }
            ],
        },
    )
    current = "rerun-id" if rerun else PRODUCTION_RUN_ID
    if rerun:
        _write(
            runs / "20240107" / current / "manifest.json",
            {
                "run_id": current,
                "as_of": SIGNAL_DATE,
                "status": "success",
                "pipeline_type": "production_daily",
            },
        )
    for name in REQUIRED_REPORT_ARTIFACTS:
        target = reports / SIGNAL_DATE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fixture", encoding="ascii")
    observation = reports / "observation.json"
    _write(observation, {})
    _write(
        reports / SIGNAL_DATE / "production_summary.json",
        {
            "artifact_name": "production_daily_summary",
            "as_of": SIGNAL_DATE,
            "run_id": current,
            "observation_log_path": str(observation),
            "artifacts": [str(reports / SIGNAL_DATE / "predictions.parquet")],
        },
    )
    return reports, runs, directory, original, manifest


def _load(reports, runs):
    return load_shadow_sources(reports_root=reports, runs_root=runs, observation_as_of=SIGNAL_DATE)


def test_historical_original_publication_survives_rerun_without_rewrites(tmp_path):
    reports, runs, directory, original, _ = _fixture(tmp_path)
    files = [
        original,
        directory / "manifest.json",
        directory / "predictions.parquet",
        reports / SIGNAL_DATE / "production_summary.json",
    ]
    before = {path: file_sha256(path) for path in files}
    rows, manifests, hashes = _load(reports, runs)
    assert len(rows) == 12
    assert set(rows.production_run_id) == {PRODUCTION_RUN_ID}
    assert manifests[0]["production_run_id"] == PRODUCTION_RUN_ID
    assert hashes[SIGNAL_DATE] == before[directory / "predictions.parquet"]
    assert {path: file_sha256(path) for path in files} == before


def test_historical_loader_reaches_observation_consumer(tmp_path, monkeypatch):
    service, sessions, _ = observation_fixture(tmp_path, monkeypatch)
    _fixture(tmp_path)
    monkeypatch.setattr(
        "ashare_quant.monitoring.performance_observation.service.load_shadow_sources",
        load_shadow_sources,
    )
    result = service.run(sessions[6])
    rows = pd.read_parquet(result.output_dir / "observation.parquet")
    assert len(rows) == 6
    assert set(rows.production_run_id) == {PRODUCTION_RUN_ID}
    assert service.run(sessions[6]).idempotent


def test_current_publication_gate_is_unchanged(tmp_path):
    reports, runs, _, original, _ = _fixture(tmp_path, rerun=False)
    value = _json(original)
    value["stages"] = []
    _write(original, value)
    assert len(_load(reports, runs)[0]) == 12
    (reports / SIGNAL_DATE / "ranking.csv").unlink()
    with pytest.raises(DataValidationError, match="missing artifacts"):
        _load(reports, runs)


def test_ordinary_publication_does_not_accept_historical_expected_run(tmp_path):
    reports, runs, _, _, _ = _fixture(tmp_path)
    with pytest.raises(DataValidationError, match="summary run_id mismatch"):
        validate_production_publication(
            reports_root=reports,
            runs_root=runs,
            as_of=SIGNAL_DATE,
            expected_run_id=PRODUCTION_RUN_ID,
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "failed",
        "date",
        "identity",
        "type",
        "schema",
        "duplicate_run",
        "missing_stage",
        "duplicate_stage",
        "stage_failed",
        "result_warning",
        "result_name",
        "missing_hash",
        "wrong_hash",
        "missing_reference",
        "conflicting_alias",
        "shadow_id",
    ],
)
def test_historical_source_evidence_defects_fail_closed(tmp_path, mutation):
    reports, runs, directory, original, _ = _fixture(tmp_path)
    run = _json(original)
    result = run["stages"][0]["result"]
    expected = "historical"
    if mutation == "missing":
        original.unlink()
        expected = "expected one run manifest"
    elif mutation == "duplicate_run":
        _write(runs / "20240108" / PRODUCTION_RUN_ID / "manifest.json", run)
        expected = "expected one run manifest"
    elif mutation in {"failed", "date", "identity", "type", "schema", "shadow_id"}:
        key, value = {
            "failed": ("status", "failed"),
            "date": ("as_of", "20240104"),
            "identity": ("run_id", "other"),
            "type": ("pipeline_type", "daily"),
            "schema": ("schema_version", 2),
            "shadow_id": ("shadow_run_id", "other"),
        }[mutation]
        run[key] = value
    elif mutation == "missing_stage":
        run["stages"] = []
    elif mutation == "duplicate_stage":
        run["stages"] *= 2
    elif mutation == "stage_failed":
        run["stages"][0]["status"] = "failed"
    elif mutation == "result_warning":
        result["status"] = "warning"
    elif mutation == "result_name":
        result["name"] = "unrelated"
    elif mutation == "missing_hash":
        result["artifact_hashes"].pop(str(directory / "manifest.json"))
    elif mutation == "wrong_hash":
        result["artifact_hashes"][str(directory / "predictions.parquet")] = "0" * 64
    elif mutation == "missing_reference":
        result["artifact_paths"] = []
    elif mutation == "conflicting_alias":
        result["artifact_hashes"][f"reports/shadow_predictions/{SIGNAL_DATE}/manifest.json"] = (
            "0" * 64
        )
    if mutation != "missing":
        _write(original, run)
    with pytest.raises(DataValidationError, match=expected):
        _load(reports, runs)


@pytest.mark.parametrize(
    "identifier",
    ["*", "production-?", "[p]*", "../production-run", "/absolute/production-run", "a/b", "..", ""],
)
def test_historical_run_id_cannot_inject_globs_or_paths(tmp_path, identifier):
    reports, runs, directory, _, manifest = _fixture(tmp_path)
    _write(directory / "manifest.json", {**manifest, "production_run_id": identifier})
    with pytest.raises(DataValidationError, match="safe identifier"):
        _load(reports, runs)


@pytest.mark.parametrize("mutation", ["missing", "invalid_json", "invalid_identity", "date"])
def test_bad_current_summary_does_not_authorize_historical_fallback(tmp_path, mutation):
    reports, runs, _, _, _ = _fixture(tmp_path)
    path = reports / SIGNAL_DATE / "production_summary.json"
    if mutation == "missing":
        path.unlink()
    elif mutation == "invalid_json":
        path.write_text("{", encoding="ascii")
    else:
        payload = _json(path)
        payload["artifact_name" if mutation == "invalid_identity" else "as_of"] = "wrong"
        _write(path, payload)
    with pytest.raises(DataValidationError, match="production summary"):
        _load(reports, runs)


def test_relative_publication_paths_resolve_against_configured_root(tmp_path, monkeypatch):
    reports, runs, directory, original, _ = _fixture(tmp_path)
    run = _json(original)
    stage = run["stages"][0]["result"]
    stage["artifact_paths"] = [
        f"reports/shadow_predictions/{SIGNAL_DATE}/{name}"
        for name in ("manifest.json", "predictions.parquet")
    ]
    stage["artifact_hashes"] = {
        path: file_sha256(directory / Path(path).name) for path in stage["artifact_paths"]
    }
    _write(original, run)
    elsewhere = tmp_path / "unrelated-working-directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert len(_load(reports, runs)[0]) == 12


def _rehash(directory, mutate):
    path = directory / "predictions.parquet"
    rows = pd.read_parquet(path)
    mutate(rows)
    digest = logical_prediction_hash(rows)
    rows["prediction_hash"] = digest
    rows.to_parquet(path, index=False)
    manifest = _json(directory / "manifest.json")
    manifest.update(prediction_hash=digest, parquet_file_sha256=file_sha256(path))
    _write(directory / "manifest.json", manifest)


def _pin(original, directory):
    run = _json(original)
    result = run["stages"][0]["result"]
    for name in ("manifest.json", "predictions.parquet"):
        path = str(directory / name)
        if path not in result["artifact_paths"]:
            result["artifact_paths"].append(path)
        result["artifact_hashes"][path] = file_sha256(Path(path))
    _write(original, run)


@pytest.mark.parametrize("mutation", ["manifest", "parquet", "rehash"])
def test_original_pins_reject_tampered_or_self_rehashed_bundle(tmp_path, mutation):
    reports, runs, directory, _, manifest = _fixture(tmp_path)
    if mutation == "manifest":
        _write(directory / "manifest.json", {**manifest, "unbound_note": "tampered"})
    elif mutation == "parquet":
        path = directory / "predictions.parquet"
        rows = pd.read_parquet(path)
        rows.loc[0, "prediction_score"] += 1
        rows.to_parquet(path, index=False)
    else:
        _rehash(directory, lambda rows: rows.__setitem__("prediction_score", 99.0))
    with pytest.raises(DataValidationError, match="hash"):
        _load(reports, runs)


@pytest.mark.parametrize(
    "column", ["trade_date", "production_run_id", "feature_hash", "access_policy"]
)
def test_historical_path_still_validates_rows_after_publication_hashes(tmp_path, column):
    reports, runs, directory, original, _ = _fixture(tmp_path)
    _rehash(directory, lambda rows: rows.__setitem__(column, "wrong"))
    _pin(original, directory)
    with pytest.raises(
        DataValidationError, match="signal date|differs from manifest|not prospective"
    ):
        _load(reports, runs)


def _sidecar(reports, directory, *, qualification=False):
    model = "retrained-model"
    qualifier = "qualification-1" if qualification else None
    output = (
        directory / "qualification" / qualifier / model
        if qualifier
        else directory / "retrained" / model
    )
    lineage = {
        "model_id": model,
        "model_origin": "retrained_challenger",
        "parent_model_id": "champion-model",
        "training_request_id": "request-1",
        "training_run_id": "training-1",
        "validation_run_id": "validation-1",
    }
    isolation = {
        "qualification_run_id": qualifier,
        "qualification_only": qualification,
        "promotion_forbidden": qualification,
        "trading_forbidden": qualification,
    }
    validation_root = reports / "retraining_validation/validation-1"
    children = {
        "offline_validation_hash": "offline/metrics.json",
        "executable_validation_hash": "executable/summary.json",
        "shadow_eligibility_hash": "shadow/eligibility.json",
        "evidence_hash": "evidence.json",
    }
    for name in children.values():
        _write(validation_root / name, {"model_id": model, "fixture": name})
    validation = {
        "schema_version": 1,
        "artifact_name": "retrained_challenger_validation_manifest",
        "validation_identity": "a" * 64,
        "run_id": "validation-1",
        "model_id": model,
        "candidate_registration_id": "registration-1",
        "training_run_id": "training-1",
        "feature_hash": "feature-hash",
        "universe_hash": "training-universe",
        "label_hash": "labels",
        "config_hash": "config",
        "artifact_hash": "artifact",
        "promotion_ready": False,
        "git_commit": None,
        "git_dirty": False,
        **isolation,
        **{key: file_sha256(validation_root / name) for key, name in children.items()},
    }
    _write(validation_root / "manifest.json", validation)
    rows = _shadow_predictions().iloc[:2].copy()
    rows["native_horizon"] = rows["native_horizon"].astype("Int64")
    for key, value in lineage.items():
        rows[key] = value
    rows["model_role"] = "challenger_h5"
    rows["shadow_run_id"] = "retrained-shadow-1"
    rows["qualification_run_id"] = qualifier or ""
    rows["qualification_only"] = qualification
    digest = logical_prediction_hash(rows)
    rows["prediction_hash"] = digest
    manifest = {
        "schema_version": 1,
        "artifact_name": "shadow_prediction_bundle",
        "bundle_kind": "retrained_challenger_sidecar",
        **lineage,
        **isolation,
        "production_run_id": PRODUCTION_RUN_ID,
        "production_shadow_run_id": "shadow-run",
        "shadow_run_id": "retrained-shadow-1",
        "prediction_rows": len(rows),
        "prediction_hash": digest,
        "feature_hash": "feature-hash",
        "universe_hash": UNIVERSE_HASH,
        "validation_manifest_hash": file_sha256(validation_root / "manifest.json"),
        "models": [
            {
                **lineage,
                **isolation,
                "access_policy": "prospective_production",
                "model_role": "challenger_h5",
            }
        ],
    }
    publish_shadow_bundle(output_dir=output, predictions=rows, manifest_without_file_hash=manifest)
    return output


@pytest.mark.parametrize("qualification", [False, True])
def test_pinned_sidecar_retains_qualification_scope_through_monitor(
    tmp_path, monkeypatch, qualification
):
    from ashare_quant.monitoring.performance.loader import load_observation_sources

    service, sessions, _ = observation_fixture(tmp_path, monkeypatch)
    reports, _, directory, original, _ = _fixture(tmp_path)
    sidecar = _sidecar(reports, directory, qualification=qualification)
    _pin(original, sidecar)
    monkeypatch.setattr(
        "ashare_quant.monitoring.performance_observation.service.load_shadow_sources",
        load_shadow_sources,
    )
    service.run(sessions[6])
    loaded = load_observation_sources(reports, sessions[6])
    model = loaded.model_lineage["retrained-model"]
    assert model["qualification_only"] is qualification
    assert model["qualification_run_id"] == ("qualification-1" if qualification else "")
    assert model["signals"][SIGNAL_DATE]["source_sha256"] == file_sha256(
        sidecar / "predictions.parquet"
    )


@pytest.mark.parametrize("qualification", [False, True])
def test_historical_sidecar_requires_own_publication_pins(tmp_path, qualification):
    reports, runs, directory, original, _ = _fixture(tmp_path)
    sidecar = _sidecar(reports, directory, qualification=qualification)
    with pytest.raises(DataValidationError, match="own publication hash binding"):
        _load(reports, runs)
    _pin(original, sidecar)
    rows, manifests, _ = _load(reports, runs)
    assert len(rows) == 14
    assert len(manifests) == 2


@pytest.mark.parametrize("qualification", [False, True])
def test_self_rehashed_sidecar_cannot_borrow_base_publication(tmp_path, qualification):
    reports, runs, directory, original, _ = _fixture(tmp_path)
    sidecar = _sidecar(reports, directory, qualification=qualification)
    _pin(original, sidecar)
    _rehash(sidecar, lambda rows: rows.__setitem__("prediction_score", 999.0))
    with pytest.raises(DataValidationError, match="publication hash mismatch"):
        _load(reports, runs)


@pytest.mark.parametrize(
    "mutation", ["base_shadow", "row_lineage", "validation_hash", "child_hash", "qualification_row"]
)
def test_historical_sidecar_provenance_is_independent(tmp_path, mutation):
    reports, runs, directory, original, _ = _fixture(tmp_path)
    sidecar = _sidecar(reports, directory, qualification=mutation == "qualification_row")
    manifest = _json(sidecar / "manifest.json")
    if mutation == "base_shadow":
        _write(sidecar / "manifest.json", {**manifest, "production_shadow_run_id": "other"})
    elif mutation == "validation_hash":
        _write(sidecar / "manifest.json", {**manifest, "validation_manifest_hash": "0" * 64})
    elif mutation == "child_hash":
        _write(reports / "retraining_validation/validation-1/evidence.json", {"tampered": True})
    else:
        column = "qualification_run_id" if mutation == "qualification_row" else "training_run_id"
        _rehash(sidecar, lambda rows: rows.__setitem__(column, "unrelated"))
    _pin(original, sidecar)
    with pytest.raises(DataValidationError, match="mismatch"):
        _load(reports, runs)


def test_signal_cutoff_still_excludes_uncommitted_future_source(tmp_path):
    reports, runs, _, _, _ = _fixture(tmp_path)
    (reports / "shadow_predictions/20240108").mkdir()
    rows, _, _ = load_shadow_sources(
        reports_root=reports,
        runs_root=runs,
        observation_as_of="20240109",
        signal_cutoff=SIGNAL_DATE,
    )
    assert len(rows) == 12
