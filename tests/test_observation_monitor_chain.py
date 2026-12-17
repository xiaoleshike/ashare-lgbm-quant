"""Offline contract between prospective Shadow, observation and formal monitoring."""

import json
from copy import deepcopy

import pandas as pd
import pytest
from tests import test_monitoring
from tests.shadow_receipts import receipt
from tests.test_performance_observation import automatic_observation_fixture

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import (
    canonical_payload_hash,
    file_sha256,
    logical_prediction_hash,
    publish_shadow_bundle,
)
from ashare_quant.monitoring.performance.loader import load_observation_sources
from ashare_quant.monitoring.performance.service import PerformanceMonitoringService
from ashare_quant.monitoring.performance_observation import service as observation
from ashare_quant.monitoring.performance_observation import validation
from ashare_quant.monitoring.performance_observation.storage import (
    logical_observation_hash,
    observation_source_identity,
    read_observation_artifact,
)
from ashare_quant.utils.manifest import atomic_write_json


def _chain(tmp_path, monkeypatch, *, days=2, late=False, first_at=None):
    service, sessions, template = automatic_observation_fixture(tmp_path, monkeypatch)
    _, manifests, _ = observation.load_shadow_sources()
    monkeypatch.setattr(observation, "load_shadow_sources", validation.load_shadow_sources)
    monkeypatch.setattr(
        validation, "validate_production_publication", lambda **kw: {"run_id": "run-" + kw["as_of"]}
    )
    for day, codes in zip(
        sessions[:days],
        [("000001.SZ", "000002.SZ"), ("000001.SZ", "000004.SZ")][:days],
        strict=True,
    ):
        universe = canonical_payload_hash([{"trade_date": day, "ts_code": code} for code in codes])
        rows = template.assign(
            trade_date=day,
            ts_code=template["rank"].map({1: codes[0], 2: codes[1]}),
            native_horizon=template.native_horizon.astype("Int64"),
            shadow_run_id="shadow-" + day,
            production_run_id="run-" + day,
            universe_hash=universe,
        )
        rows["prediction_hash"] = logical_prediction_hash(rows)
        at = (
            sessions[1] + "T01:30:00+00:00"
            if late and day == sessions[0]
            else day + "T12:00:00+00:00"
        )
        if day == sessions[0] and first_at:
            at = first_at
        publish_shadow_bundle(
            output_dir=service.reports_root / "shadow_predictions" / day,
            predictions=rows,
            manifest_without_file_hash={
                **manifests[0],
                "source_signal_date": day,
                "execution_generated_at": at,
                "production_run_id": "run-" + day,
                "shadow_run_id": "shadow-" + day,
                "prediction_rows": len(rows),
                "prediction_hash": logical_prediction_hash(rows),
                "universe_hash": universe,
            },
        )
        receipt(service.reports_root, day, at=at)
    return service, sessions


@pytest.mark.parametrize("split", [False, True])
def test_daily_universes_in_one_or_two_batches(tmp_path, monkeypatch, split):
    service, dates = _chain(tmp_path, monkeypatch)
    if split:
        service.run(dates[6])
    result = service.run(dates[7])
    assert service.run(dates[7]).idempotent
    sources = load_observation_sources(service.reports_root, dates[7])
    assert len(sources.observations) == 12
    assert sources.observations.universe_hash.nunique() == 2
    assert result.observation_rows == (6 if split else 12)
    monitor = PerformanceMonitoringService(
        reports_root=service.reports_root, config_path=service.config_path
    )
    built = monitor.build(dates[7])
    assert len(built.metrics) == 3
    by_day = sources.observations[["signal_date", "universe_hash"]].drop_duplicates()
    assert set(built.metrics.universe_hash) == {
        canonical_payload_hash(by_day.sort_values("signal_date").to_dict("records"))
    }


def test_automatic_batch_reaches_formal_monitor_with_legacy_history(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch)
    monkeypatch.setattr(test_monitoring, "AS_OF", dates[8])
    monitor, paths = test_monitoring.monitoring_fixture(tmp_path, observation_date="20240103")
    previous = {p: p.read_bytes() for p in paths}
    result = service.run(dates[7])
    artifact = read_observation_artifact(result.output_dir)
    assert artifact is not None and artifact[1]["schema_version"] == 2
    assert service.run(dates[8]).observation_rows == 0
    assert len(load_observation_sources(service.reports_root, dates[8]).observations) == 14
    output = monitor.run(dates[8]).output_dir
    manifest = json.loads((output / "performance/manifest.json").read_text())
    assert manifest["row_counts"]["observations"] == 14
    assert manifest["row_counts"]["prospective_observations"] == 12
    assert manifest["shadow_timing"]["counts"]["UNVERIFIED"] == 2
    assert len(manifest["source_observation_hashes"]) == 3
    assert all(p.read_bytes() == value for p, value in previous.items())


def test_v2_empty_only_is_not_evidence_of_performance(tmp_path, monkeypatch):
    service, dates, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    result = service.run(dates[5])
    assert result.observation_rows == 0
    monitor = PerformanceMonitoringService(
        reports_root=service.reports_root, config_path=service.config_path
    )
    built = monitor.build(dates[5])
    assert built.metrics.empty
    assert built.summary["warnings"] == [
        "insufficient observations: no mature performance observations"
    ]


def test_same_signal_new_horizon_retains_immutable_population(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch, days=1)
    first = service.run(dates[6])
    original = first.manifest_path.read_bytes()
    second = service.run(dates[11])
    assert second.observation_rows == 4
    sources = load_observation_sources(service.reports_root, dates[11])
    rows = sources.observations.query("model_id == 'ensemble-model'")
    assert rows.groupby("horizon").size().to_dict() == {5: 2, 10: 2}
    assert first.manifest_path.read_bytes() == original


def test_empty_catchup_still_checks_prior_shadow_binding(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch, days=1)
    first = service.run(dates[6])
    before = first.manifest_path.read_bytes()
    bundle = service.reports_root / "shadow_predictions" / dates[0]
    path = bundle / "predictions.parquet"
    rows = pd.read_parquet(path)
    rows.loc[0, "prediction_score"] += 0.01
    rows["prediction_hash"] = logical_prediction_hash(rows)
    rows.to_parquet(path, index=False)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(
        prediction_hash=logical_prediction_hash(rows), parquet_file_sha256=file_sha256(path)
    )
    atomic_write_json(manifest_path, manifest)
    with pytest.raises(DataValidationError, match="previously observed shadow source changed"):
        service.run(dates[7])
    assert first.manifest_path.read_bytes() == before
    assert not (first.output_dir.parent / dates[7]).exists()


def test_original_v2_lineage_is_local_to_each_batch(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch)
    for cutoff in dates[6:8]:
        result = service.run(cutoff)
        # Reproduce the pre-extension, one-Universe-per-batch v2 serialization.
        m = json.loads(result.manifest_path.read_text())
        del m["lineage_contract"]
        del m["shadow_timing"]
        for model in m["model_lineage"]:
            (signal,) = model.pop("signals").values()
            model["universe_hash"] = signal["universe_hash"]
        base = {
            k: m[k]
            for k in (
                "observation_as_of",
                "shadow_prediction_hashes",
                "history_observation_hashes",
                "calendar_hash",
                "label_hash",
                "label_manifest_identity",
                "config_hash",
            )
        }
        m["source_identity_hash"] = canonical_payload_hash(
            [canonical_payload_hash(base), m["label_generation"], m["coverage"]]
        )
        atomic_write_json(result.manifest_path, m)
    assert len(load_observation_sources(service.reports_root, dates[7]).observations) == 12
    champion = next(x for x in m["model_lineage"] if x["model_role"] == "champion")
    champion["universe_hash"] = "wrong-day"
    atomic_write_json(result.manifest_path, m)
    with pytest.raises(DataValidationError, match="universe_hash"):
        load_observation_sources(service.reports_root, dates[7])


def test_rehashed_signal_sources_and_observation_tampering(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch)
    result = service.run(dates[7])
    original = json.loads(result.manifest_path.read_text())
    path = result.output_dir / "observation.parquet"
    rows = pd.read_parquet(path)
    for field, value in [
        ("prediction_score", 0.45),
        ("universe_hash", "replaced"),
        ("ts_code", "000009.SZ"),
        ("shadow_run_id", "wrong"),
        ("exit_date", dates[8]),
        ("future_excess_ret", 0.123),
        ("observation_id", "invented"),
    ]:
        altered = rows.copy()
        altered.loc[0, field] = value
        altered.to_parquet(path, index=False)
        manifest = {
            **original,
            "parquet_file_sha256": file_sha256(path),
            "observation_hash": logical_observation_hash(altered),
        }
        manifest["source_identity_hash"] = observation_source_identity(manifest)
        atomic_write_json(result.manifest_path, manifest)
        with pytest.raises(DataValidationError):
            load_observation_sources(service.reports_root, dates[7])


def test_rehashed_manifest_does_not_override_batch_invariants(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch)
    result = service.run(dates[7])
    original = json.loads(result.manifest_path.read_text())
    for case in (
        "source",
        "swap",
        "counts",
        "reasons",
        "maturity",
        "version",
        "policy",
        "producer",
        "history",
        "runs",
        "immature_model",
        "lineage_version",
    ):
        m = deepcopy(original)
        model = next(x for x in m["model_lineage"] if x["model_role"] == "champion")
        signals = model["signals"]
        if case == "source":
            signals[dates[0]]["source_sha256"] = "unbound"
        elif case == "swap":
            signals[dates[0]], signals[dates[1]] = signals[dates[1]], signals[dates[0]]
        elif case == "counts":
            m["coverage"]["total_mature_rows"] += 1
        elif case == "reasons":
            m["coverage"]["reason_counts"] = {}
        elif case == "maturity":
            m["maturity_through"] = dates[6]
        elif case == "version":
            m["schema_version"] = 99
        elif case == "policy":
            m["contracts"]["inference_called"] = True
        elif case == "history":
            m["history_observation_hashes"]["20240101"] = "invented"
        elif case == "runs":
            m["production_run_ids"] = ["not-the-frozen-run"]
        elif case == "immature_model":
            immature = next(x for x in m["model_lineage"] if x["model_id"] == "challenger-h10")
            immature["signals"][dates[1]]["native_horizon"] = 20
        elif case == "lineage_version":
            m["lineage_contract"] = "model_signal_lineage_v999"
        else:
            m["label_generation"]["contract"] = "unknown"
        m["source_identity_hash"] = observation_source_identity(m)
        atomic_write_json(result.manifest_path, m)
        with pytest.raises(DataValidationError):
            load_observation_sources(service.reports_root, dates[7])


def test_stable_identity_change_in_later_batch_blocks_monitor(tmp_path, monkeypatch):
    service, dates = _chain(tmp_path, monkeypatch)
    service.run(dates[6])
    second = service.run(dates[7])
    m = json.loads(second.manifest_path.read_text())
    ensemble = next(x for x in m["model_lineage"] if x["model_role"] == "multi_horizon_ensemble")
    ensemble["source_models"][0] = "substitute"
    m["source_identity_hash"] = observation_source_identity(m)
    atomic_write_json(second.manifest_path, m)
    with pytest.raises(DataValidationError, match="model lineage changed"):
        load_observation_sources(service.reports_root, dates[7])
