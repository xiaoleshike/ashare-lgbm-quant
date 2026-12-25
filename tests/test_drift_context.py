from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ashare_quant.config.settings import FeatureDriftAlertSettings
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring import drift_context as dc
from ashare_quant.monitoring.current_drift import measure_current_drift
from ashare_quant.monitoring.rank_drift import rank_diagnostic

RANK = "cs_rank_positive_ret_ratio_5d"


def test_shock_and_sustained_drift_require_consecutive_sessions():
    limits = FeatureDriftAlertSettings()
    base = pd.DataFrame({"x": range(100)})
    shock = base + 500
    dates = [str(i) for i in range(22, 0, -1)]
    history = {d: base for d in dates[1:21]}

    def kind():
        return dc._continuous(base, shock, history, dates, ("x",), limits)[0]["interpretation"]

    assert kind() == "POSSIBLE_SHORT_SHOCK"
    history["21"] = history["20"] = shock
    assert kind() == "PERSISTENT_FIXED_DRIFT"
    history["20"] = base.assign(x=float("nan"))
    assert kind() == "INDETERMINATE"
    del history["20"]
    history["1"] = shock
    assert kind() == "INDETERMINATE"


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def context(tmp_path, monkeypatch):
    cfg = SimpleNamespace(
        paths=SimpleNamespace(parquet_store=tmp_path / "raw", paper_trading=tmp_path / "paper"),
        data=SimpleNamespace(calendar_exchange="SSE"),
        monitoring=SimpleNamespace(
            alerts=SimpleNamespace(feature_drift=FeatureDriftAlertSettings())
        ),
    )
    dates = pd.date_range("2024-01-01", "2024-03-31")
    flags = {dt.strftime("%Y%m%d"): dt.weekday() < 5 for dt in dates}
    monkeypatch.setattr(dc, "calendar_flags", lambda *args: flags)
    sessions = [d for d, v in flags.items() if v]
    day = sessions[-2]
    prior = sessions[-3]
    calls = []

    def checked(*, reports_root, runs_root, as_of):
        assert as_of < day
        calls.append(as_of)
        return json.loads((reports_root / as_of / "production_summary.json").read_text())

    monkeypatch.setattr(dc, "validate_production_publication", checked)
    monkeypatch.setattr(
        dc, "_find_run_manifest", lambda root, run_id: tmp_path / run_id / "run.json"
    )
    keys = pd.DataFrame({"ts_code": ["a", "b", "c"]})

    def produce(date):
        folder = tmp_path / date
        summary = {"run_id": date, "model_id": "model", "completed_time": f"{date}T16:00:00+08:00"}
        _write(
            folder / "run.json",
            {
                "stages": [
                    {
                        "name": "monitoring",
                        "status": "success",
                        "end_time": f"{date}T16:30:00+08:00",
                    }
                ]
            },
        )
        _write(folder / "production_summary.json", summary)
        keys.to_parquet(folder / "predictions.parquet")
        for name in ("manifest.json", "candidates.csv", "candidates_manifest.json"):
            _write(folder / name, {})
        hashes = {
            k: file_sha256(folder / v)
            for k, v in {
                "production_summary": "production_summary.json",
                "predictions": "predictions.parquet",
                "prediction_manifest": "manifest.json",
                "candidates": "candidates.csv",
                "candidate_manifest": "candidates_manifest.json",
            }.items()
        }
        drift = measure_current_drift(
            keys.assign(trade_date=date, x=[1.0, 2.0, 3.0], **{RANK: [0.5, 0.5, 1.0]}),
            features=("x", RANK),
            as_of=date,
            model_id="model",
            feature_hash="hash",
            root=tmp_path / "current_drift",
            source_hashes=hashes,
        )
        path = tmp_path / "model_monitor" / date / "manifest.json"
        _write(
            path,
            {
                "schema_version": 1,
                "artifact_name": "production_monitor_manifest",
                "as_of": date,
                "model_id": "model",
                "feature_hash": "hash",
                "run_id": "monitor",
                "source_artifact_hashes": {
                    **hashes,
                    "current_drift_manifest": drift["manifest_hash"],
                },
                "drift_reference": drift,
            },
        )
        _write(
            folder / "closed_loop" / date / "manifest.json",
            {
                "created_at": f"{date}T17:00:00+08:00",
                "monitor_run_id": "monitor",
                "closed_loop_id": date,
                "stages": [
                    {
                        "name": "monitoring",
                        "status": "success",
                        "artifact_hashes": {str(path): file_sha256(path)},
                    }
                ],
            },
        )
        return drift, hashes

    produce(sessions[0])
    old, _ = produce(prior)
    fixed, pins = produce(day)
    sources = SimpleNamespace(as_of=day, model_id="model", feature_hash="hash", source_hashes=pins)

    def build():
        return dc.build_drift_context(cfg, tmp_path, sources, keys, fixed)

    return SimpleNamespace(
        build=build,
        prior=prior,
        flags=flags,
        sessions=sessions,
        produce=produce,
        sample=Path(old["manifest_path"]).parent / "sample.parquet",
        calls=calls,
    )


def test_dated_history_scope_excludes_future_and_unverified_calendar(context):
    c = context
    assert c.build()["status"] == "WARMUP"
    for d in c.sessions[-22:-3]:
        c.produce(d)
    ready = c.build()
    assert ready["status"] == "READY" and len(ready["history"]) == 20
    assert ready["features"][0]["interpretation"] == "NORMAL"
    assert [row["feature"] for row in ready["features"]] == ["x"]
    (rank,) = ready["rank_diagnostics"]
    assert rank["status"] == "READY"
    assert rank["median_prior_pair_distance"] == rank["median_distance_to_history"] == 0
    c.produce(c.sessions[-1])
    assert c.build() == ready
    c.flags[c.prior] = None
    assert c.build()["status"] == "CALENDAR_UNVERIFIED"


def test_history_requires_seal_measurement_and_timeliness(context, tmp_path):
    c = context
    path = tmp_path / c.prior / "closed_loop" / c.prior / "manifest.json"
    obj = json.loads(path.read_text())
    _write(path, {**obj, "created_at": f"{c.sessions[-2]}T09:30:00+08:00"})
    assert c.build()["excluded"][c.prior]["reason"] == "OUTSIDE_PUBLICATION_WINDOW"
    _write(path, obj)
    assert c.prior in c.build()["history"]
    assert c.calls == [c.prior] * 2
    c.sample.write_bytes(b"bad")
    assert c.build()["status"] == "UNVERIFIED"
    path.unlink()
    assert c.build()["excluded"][c.prior]["reason"] == "UNSEALED"


def test_monitor_stage_time_and_sample_location_are_required(context, tmp_path):
    c = context
    path = tmp_path / c.prior / "run.json"
    original = json.loads(path.read_text())
    _write(
        path,
        {"stages": [{**original["stages"][0], "end_time": f"{c.sessions[-2]}T10:30:00+08:00"}]},
    )
    assert c.build()["excluded"][c.prior]["reason"] == "OUTSIDE_PUBLICATION_WINDOW"
    _write(path, original)
    target = c.sample.rename(tmp_path / "redirect.parquet")
    c.sample.symlink_to(target)
    assert c.build()["status"] == "UNVERIFIED"


def test_altered_monitor_or_prediction_cannot_enter_pool(context, tmp_path):
    c = context
    path = tmp_path / "model_monitor" / c.prior / "manifest.json"
    before = path.read_bytes()
    path.write_bytes(before + b" ")
    assert c.build()["status"] == "UNVERIFIED"
    path.write_bytes(before)
    pd.DataFrame({"ts_code": ["wrong"]}).to_parquet(tmp_path / c.prior / "predictions.parquet")
    assert c.build()["status"] == "UNVERIFIED"


def test_tie_shape_is_not_binned_psi_or_a_return_direction():
    def ranks(raw):
        return pd.DataFrame({RANK: pd.Series(raw).rank(pct=True)})

    left = ranks([0, 0, 1, 1])
    shifted = ranks([3, 3, 3, 4, 4, 4, None])
    tied = ranks([2] * 6)
    report = rank_diagnostic(RANK, left, shifted, {"a": left}, 2)
    assert report["status"] == "WARMUP"
    assert report["fixed_distance"] == 0
    assert report["missing_ratio_delta"] == pytest.approx(1 / 7)
    assert "psi" not in report
    report = rank_diagnostic(RANK, left, tied, {"a": left, "b": shifted}, 2)
    assert report["current"]["same_rank_probability"] == 1
    assert report["median_prior_pair_distance"] == 0
    assert report["median_distance_to_history"] == pytest.approx(0.25)
    assert report["fixed_distance"] == pytest.approx(0.25)
    bad = pd.DataFrame({RANK: [0.2, 0.2]})
    assert rank_diagnostic(RANK, left, bad, {}, 2)["status"] == "UNVERIFIED"
    assert (
        rank_diagnostic(RANK, left, ranks([None]), {}, 2)["current"]["status"] == "NO_VALID_RANKS"
    )
    assert rank_diagnostic(RANK, left, tied, {"a": bad}, 2)["status"] == "HISTORY_UNVERIFIED"
