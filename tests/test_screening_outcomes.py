"""Exercise real publication and maturity code using only temporary synthetic data."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from tests.screening_fixture import seal_sources
from tests.test_labels import label_fixture_inputs, observation_label_inputs
from tests.test_screening_evidence import fixture_settings

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.scoring import add_score_percentile
from ashare_quant.models.shadow.storage import (
    canonical_payload_hash,
    file_sha256,
    logical_prediction_hash,
    publish_shadow_bundle,
)
from ashare_quant.monitoring.performance_observation.service import PerformanceObservationService
from ashare_quant.monitoring.performance_observation.storage import logical_observation_hash
from ashare_quant.research.screening import outcomes
from ashare_quant.research.screening.evidence import build_evidence
from ashare_quant.utils.manifest import atomic_write_json


def _policy(tmp_path, approved=True):
    policy = tmp_path / "research_policy.yaml"
    value = yaml.safe_load(Path("config/research_policy.yaml").read_text())
    value["prospective_lockbox"]["allowed_consumers"] = (
        ["gpt_screening_evaluation"] if approved else ["performance_observation"]
    )
    policy.write_text(yaml.safe_dump(value))
    return policy


def outcome_fixture(tmp_path, *, late=False, missing_reference=False):
    settings = fixture_settings(tmp_path, 5)
    paths = settings.paths
    day = "20240102"
    run_id = "fixture_run"
    shadow_dir = paths.reports / "shadow_predictions" / day
    reference = pd.read_parquet(paths.reports / day / "predictions.parquet")
    universe_hash = canonical_payload_hash(
        reference[["trade_date", "ts_code"]].astype(str).sort_values("ts_code").to_dict("records")
    )
    frame = add_score_percentile(reference).assign(
        model_role="champion",
        model_origin="champion",
        native_horizon=5,
        rank=range(1, len(reference) + 1),
        production_run_id=run_id,
        shadow_run_id="shadow_fixture",
        feature_hash="b" * 64,
        universe_hash=universe_hash,
        access_policy="prospective_production",
    )
    frame["prediction_hash"] = logical_prediction_hash(frame)
    payload = dict(
        execution_generated_at="2024-01-02T10:04:00+00:00",
        schema_version=1,
        artifact_name="shadow_prediction_bundle",
        production_run_id=run_id,
        shadow_run_id="shadow_fixture",
        prediction_hash=logical_prediction_hash(frame),
        feature_hash="b" * 64,
        universe_hash=universe_hash,
        prediction_rows=len(frame),
        config_hash="a" * 64,
        models=[
            dict(
                model_id="fixture-model",
                model_role="champion",
                model_origin="champion",
                access_policy="prospective_production",
                prediction_hash=logical_prediction_hash(frame),
            )
        ],
    )
    publish_shadow_bundle(
        output_dir=shadow_dir, predictions=frame, manifest_without_file_hash=payload
    )
    run_file = paths.runs / day / run_id / "manifest.json"
    run = json.loads(run_file.read_text())
    run.update(shadow_run_id="shadow_fixture", production_run_id=run_id)
    run["stages"].append(
        dict(
            name="shadow_prediction",
            start_time="2024-01-02T10:03:50+00:00",
            end_time="2024-01-02T10:04:10+00:00",
            status="success",
            result=dict(
                name="shadow_prediction",
                status="success",
                artifact_hashes={
                    str(shadow_dir / name): file_sha256(shadow_dir / name)
                    for name in ("predictions.parquet", "manifest.json")
                },
                artifact_paths=[
                    str(shadow_dir / name) for name in ("predictions.parquet", "manifest.json")
                ],
                metrics={"shadow_run_id": "shadow_fixture", "prediction_rows": len(frame)},
            ),
        )
    )
    if late:
        run["end_time"] = run["stages"][-1]["end_time"] = "2024-01-03T01:30:00+00:00"
    atomic_write_json(run_file, run)
    seal_sources(tmp_path)
    batch = build_evidence(settings, day, run_id)
    # Consult synthetic outcome inputs only after freezing the full pool.
    inputs = label_fixture_inputs() if missing_reference else observation_label_inputs()
    for name, data in inputs.items():
        if name == "trade_cal":
            continue
        if name == "index_daily":
            final = data.iloc[[0]].assign(trade_date=batch.exit_session, open=1060.0)
            data = pd.concat([data, final], ignore_index=True)
        data = data.replace({"000007.SZ": "600000.SH"})
        folder = (
            paths.processed_data / "universe_daily"
            if name == "universe"
            else paths.parquet_store / name
        )
        path = folder / "year=2024" / "month=01" / "data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_parquet(path, index=False)
    config = tmp_path / "synthetic.yaml"
    config.write_text("project_name: fixture")
    result = PerformanceObservationService(
        raw_root=paths.parquet_store,
        processed_root=paths.processed_data,
        reports_root=paths.reports,
        config_path=config,
        runs_root=paths.runs,
        label_settings=settings,
    ).run(batch.exit_session)
    return settings, batch, result.output_dir, _policy(tmp_path)


def test_policy_denied_before_any_read(tmp_path, monkeypatch):
    settings = fixture_settings(tmp_path, 5)
    batch = build_evidence(settings, "20240102", "fixture_run")
    policy = _policy(tmp_path, approved=False)
    monkeypatch.setattr(outcomes, "_champion", lambda *a: pytest.fail("read despite access policy"))
    with pytest.raises(DataValidationError, match="RESEARCH_LOCKBOX_VIOLATION"):
        outcomes.load_outcomes(settings, batch, batch.exit_session, policy)
    with pytest.raises(DataValidationError, match="RESEARCH_LOCKBOX_VIOLATION"):
        outcomes.require_evaluation(policy, "20260810", "20260910")
    policy = _policy(tmp_path)
    with pytest.raises(DataValidationError, match="immature"):
        outcomes.load_outcomes(settings, batch, "20240109", policy)
    with pytest.raises(DataValidationError, match="date"):
        outcomes.require_evaluation(policy, "20240230", "20240301")
    with pytest.raises(DataValidationError, match="reversed"):
        outcomes.require_evaluation(policy, "20240301", "20240102")


def test_screening_rejects_late_even_when_keys_and_labels_are_complete(tmp_path):
    settings, batch, directory, policy = outcome_fixture(tmp_path, late=True)
    assert (
        json.loads((directory / "manifest.json").read_text())["shadow_timing"]["counts"]["LATE"] > 0
    )
    with pytest.raises(DataValidationError, match="Shadow timing"):
        outcomes.load_outcomes(settings, batch, batch.exit_session, policy)


def test_observation_service_preserves_unavailable_keys(tmp_path):
    settings, batch, directory, policy = outcome_fixture(tmp_path)
    values = outcomes.load_outcomes(settings, batch, batch.exit_session, policy)
    assert values.keys() == set(batch.codes.values())
    assert "600000.SH" not in values
    assert values["000001.SZ"]["reason"] is None
    assert values["000001.SZ"]["value"] == pytest.approx((16 / 11) - (1060 / 1010))
    for code, reason in (
        ("000002.SZ", "missing_entry_price"),
        ("000004.SZ", "entry_suspended"),
        ("000005.SZ", "entry_not_buyable"),
    ):
        assert values[code] == {"value": None, "reason": reason}
    assert (directory / "manifest.json").exists()
    with pytest.raises(DataValidationError, match="incomplete"):
        outcomes.load_outcomes(settings, batch, "20240111", policy)


def test_evidence_must_match_original_production_shadow_and_calendar(tmp_path):
    settings, batch, directory, policy = outcome_fixture(tmp_path)
    cid = next(iter(batch.codes))
    for change in (
        {"run_id": "other"},
        {"model_id": "other"},
        {"feature_hash": "c" * 64},
        {"entry": "20240104"},
        {"horizon": 10},
        {"exit_session": "20240109"},
        {"codes": {k: v for k, v in batch.codes.items() if k != cid}},
        {"facts": {**batch.facts, cid: {**batch.facts[cid], "model_rank": 999}}},
        {"facts": {**batch.facts, cid: {**batch.facts[cid], "score": 42.0}}},
    ):
        with pytest.raises(DataValidationError):
            outcomes.load_outcomes(
                settings, batch.model_copy(update=change), batch.exit_session, policy
            )
    path = directory / "sources" / "labels.parquet"
    original = path.rename(tmp_path / "redirected")
    path.symlink_to(original)
    with pytest.raises(DataValidationError, match="root|symlink"):
        outcomes.load_outcomes(settings, batch, batch.exit_session, policy)


def test_rehashed_observations_cannot_change_prediction_or_outcome(tmp_path):
    settings, batch, directory, policy = outcome_fixture(tmp_path)
    parquet = directory / "observation.parquet"
    original = pd.read_parquet(parquet)
    meta = directory / "manifest.json"
    manifest = json.loads(meta.read_text())
    for field, value in (
        ("rank", 432),
        ("prediction_score", 0.7),
        ("production_run_id", "other"),
        ("model_id", "other"),
        ("observation_as_of", "20240109"),
        ("horizon", 10),
        ("shadow_run_id", "other"),
        ("prediction_hash", "d" * 64),
        ("exit_date", "20240109"),
        ("future_excess_ret", 0.0),
        ("label_status", "immature"),
        ("ts_code", "000999.SZ"),
        ("observation_id", "changed"),
        ("drop", None),
    ):
        changed = original.copy()
        if field == "drop":
            changed = changed.iloc[1:].copy()
        else:
            changed.loc[changed.ts_code.eq("000001.SZ"), field] = value
        changed.to_parquet(parquet, index=False)
        atomic_write_json(
            meta,
            {
                **manifest,
                "parquet_file_sha256": file_sha256(parquet),
                "observation_hash": logical_observation_hash(changed),
            },
        )
        with pytest.raises(DataValidationError):
            outcomes.load_outcomes(settings, batch, batch.exit_session, policy)


def test_no_projection_if_shadow_replaced_or_legacy_artifact(tmp_path):
    settings, batch, directory, policy = outcome_fixture(tmp_path)
    manifest = directory / "manifest.json"
    original = json.loads(manifest.read_text())
    atomic_write_json(manifest, {**original, "schema_version": 1})
    with pytest.raises(DataValidationError, match="observation manifest"):
        outcomes.load_outcomes(settings, batch, batch.exit_session, policy)
    atomic_write_json(manifest, original)
    shadow = settings.paths.reports / "shadow_predictions" / batch.as_of / "predictions.parquet"
    shadow.write_bytes(shadow.read_bytes() + b"changed")
    with pytest.raises(DataValidationError, match="hash"):
        outcomes.load_outcomes(settings, batch, batch.exit_session, policy)


def test_verified_adjustment_quarantine_reaches_screening_without_becoming_zero(tmp_path):
    from ashare_quant.labels.validation import validate_label_frame

    settings, batch, directory, policy = outcome_fixture(tmp_path, missing_reference=True)
    labels = pd.read_parquet(directory / "sources" / "labels.parquet")
    legacy = validate_label_frame(labels, settings.labels.quantile_buckets, (5,))
    assert not legacy.ok and "adjustment_chain_conflict" in str(legacy.errors)
    values = outcomes.load_outcomes(settings, batch, batch.exit_session, policy)
    assert set(values) == set(batch.codes.values())
    assert values["000001.SZ"] == {"value": None, "reason": "adjustment_chain_conflict"}
    assert values["000002.SZ"] == {"value": None, "reason": "missing_entry_price"}


def test_legacy_v2_conflict_masked_after_original_receipt_validation(tmp_path):
    from ashare_quant.monitoring.performance_observation.storage import (
        observation_source_identity,
        source_content_hash,
    )

    settings, batch, directory, policy = outcome_fixture(tmp_path)
    path = directory / "manifest.json"
    m = json.loads(path.read_text())
    # Simulate a batch produced before the reference-chain check existed.
    del m["label_generation"]["adjustment_policy"]
    daily = directory / "sources/daily.parquet"
    quotes = pd.read_parquet(daily)
    quotes.loc[quotes.ts_code.eq("000001.SZ"), "pre_close"] = 999.0
    quotes.to_parquet(daily, index=False)
    m["label_generation"]["input_hashes"]["daily"] = source_content_hash(quotes)
    m["source_file_hashes"]["daily"] = file_sha256(daily)
    m["source_identity_hash"] = observation_source_identity(m)
    atomic_write_json(path, m)
    original = file_sha256(path)
    values = outcomes.load_outcomes(settings, batch, batch.exit_session, policy)
    assert values["000001.SZ"] == {"value": None, "reason": "adjustment_chain_conflict"}
    assert file_sha256(path) == original
