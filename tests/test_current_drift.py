from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.monitoring.alerts.evaluator import _health_metric
from ashare_quant.monitoring.current_drift import measure_current_drift


def test_current_drift_freezes_reference_and_detects_changed_distribution(tmp_path):
    def measure(date, values):
        frame = pd.DataFrame(
            {"trade_date": [date] * 4, "ts_code": ["a", "b", "c", "d"], "x": values}
        )
        return measure_current_drift(
            frame,
            features=("x",),
            model_id="model",
            feature_hash="features",
            as_of=date,
            root=tmp_path,
            source_hashes={"predictions": date},
        )

    first = measure("20240102", [1.0, 2.0, 3.0, 4.0])
    assert first["status"] == "WARMUP"
    assert _health_metric({"drift_reference": first}, "maximum_feature_psi") is None
    second = measure("20240103", [10.0, 20.0, 30.0, 40.0])
    assert second["status"] == "CURRENT"
    assert second["reference_end_date"] == "20240102"
    assert second["metrics"]["maximum_feature_psi"] > 0
    assert second == measure("20240103", [10.0, 20.0, 30.0, 40.0])
    baseline = next((tmp_path / "references").glob("*/sample.parquet"))
    frame = pd.read_parquet(baseline)
    frame.loc[0, "x"] = 100.0
    frame.to_parquet(baseline, index=False)
    with pytest.raises(DataValidationError, match="integrity"):
        measure("20240104", [2.0, 3.0, 4.0, 5.0])


def test_stale_drift_does_not_generate_current_threshold_measurements():
    health = {"drift_reference": {"status": "STALE", "metrics": {"maximum_feature_psi": 99.0}}}
    assert _health_metric(health, "maximum_feature_psi") is None


def test_monitoring_current_drift_uses_frozen_keys_and_rejects_absent_feature_rows(
    tmp_path, monkeypatch
):
    from tests.test_monitoring import AS_OF, FEATURE_HASH, MODEL_ID, monitoring_fixture

    import ashare_quant.monitoring.current_drift as drift

    service, _ = monitoring_fixture(tmp_path)
    service.current_drift = True
    processed = tmp_path / "processed"
    service.settings = service.settings.model_copy(
        update={"paths": service.settings.paths.model_copy(update={"processed_data": processed})}
    )
    monkeypatch.setattr(
        drift.ModelRegistry,
        "list_models",
        lambda self: [SimpleNamespace(model_id=MODEL_ID, artifact_path=str(tmp_path / "model"))],
    )
    monkeypatch.setattr(drift, "load_registered_feature_list", lambda *args: (("x",), FEATURE_HASH))
    path = processed / "features_daily/year=2024/month=01/data.parquet"
    path.parent.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "trade_date": [AS_OF] * 3,
            "ts_code": ["000001.SZ", "000002.SZ", "unselected"],
            "x": [1.0, None, 99.0],
        }
    )
    frame.to_parquet(path, index=False)
    result = service.run(AS_OF)
    health = json.loads((result.output_dir / "health.json").read_text())
    assert health["drift_reference"]["status"] == "WARMUP"
    summary = json.loads((result.output_dir / "monitor_summary.json").read_text())
    assert summary["drift_context"]["status"] == "WARMUP"
    assert summary["drift_context"]["diagnostic_only"]
    assert "drift_context" not in health
    manifest = json.loads((result.output_dir / "manifest.json").read_text())
    assert "drift_context" in manifest["source_artifact_hashes"]
    assert "Alerts still use the fixed" in (result.output_dir / "monitor_report.md").read_text()
    reference = next((tmp_path / "reports/current_drift/references").glob("*/sample.parquet"))
    sample = pd.read_parquet(reference)
    assert set(sample.ts_code) == {"000001.SZ", "000002.SZ"}
    assert sample.x.isna().sum() == 1
    frame.iloc[[0, 2]].to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="key coverage"):
        service.run(AS_OF)
