from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml

from ashare_quant.cli import main
from ashare_quant.config import load_settings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.features import FeatureBuilder, FeatureStore, adjustment_probe
from ashare_quant.features.adjustment_release import hold_release, publish_release
from ashare_quant.features.adjustments import (
    POLICY,
    ROOT,
    active_release,
    digest,
    verify_feature_release,
)
from ashare_quant.features.builder import feature_history_start
from ashare_quant.orchestration.lock import configured_production_lock_path, production_lock
from ashare_quant.universe import UniverseStore
from ashare_quant.utils.manifest import atomic_write_json, file_sha256, read_manifest

FIRST, THROUGH, TODAY, NEXT = "20260101", "20260102", "20260104", "20260105"
START = feature_history_start(NEXT)


def _put(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        yaml.safe_dump(
            dict(
                paths={
                    k: str(tmp_path / k)
                    for k in ("runs", "processed_data", "reports", "parquet_store")
                },
                features=dict(include_fundamentals=False),
            )
        )
    )
    s = load_settings(cfg)
    raw = s.paths.parquet_store
    s.paths.processed_data.mkdir()
    folder = s.paths.reports / "v1"
    folder.mkdir(parents=True)
    dates = [FIRST, THROUGH, NEXT]
    keys = pd.DataFrame({"ts_code": "000001.SZ", "trade_date": dates})
    quotes = keys.assign(
        close=10.0, open=10.0, high=11.0, low=9.0, pre_close=10.0, amount=200.0, vol=20.0
    )
    full = pd.date_range(START, NEXT).strftime("%Y%m%d")
    cal = pd.DataFrame(dict(cal_date=full, exchange="SSE", is_open=full.isin(dates).astype(int)))
    tables = dict(
        trade_cal=cal,
        daily=quotes,
        adj_factor=keys.assign(adj_factor=[2.0, 1.0, 1.0]),
        daily_basic=keys.assign(turnover_rate=3.0),
        index_daily=keys.assign(ts_code="000300.SH", close=100.0),
    )
    for ds, frame in tables.items():
        col = "cal_date" if ds == "trade_cal" else "trade_date"
        for month, group in frame.groupby(frame[col].str[:6]):
            _put(raw / ds / f"year={month[:4]}" / f"month={month[4:]}" / "data.parquet", group)
    _put(
        s.paths.processed_data / "universe_daily/year=2026/month=01/data.parquet",
        keys.assign(in_model_universe=True, is_suspended=False, industry="test"),
    )
    patch = keys.iloc[:2].assign(
        adj_factor=1.0,
        source_ts_code="000001.SZ",
        original_source_ts_code="000001.SZ",
        original_factor=[2.0, 1.0],
    )
    _put(folder / "patch.parquet", patch)
    evidence = dict(
        raw={
            "raw/" + p.relative_to(raw).as_posix(): file_sha256(p) for p in raw.rglob("*.parquet")
        },
        sessions=dates[:2],
    )
    atomic_write_json(folder / "evidence.json", evidence)
    manifest = dict(
        mapping_hash=SecurityIdentityResolver.from_path(
            s.security_identity.mapping_path
        ).mapping_hash,
        start_date=START,
        end_date=THROUGH,
        policy=POLICY,
        files={p.name: file_sha256(p) for p in folder.iterdir()},
        row_count=2,
        original_keys=2,
        quoted_rows=2,
        changed_rows=1,
        selected_codes=["000001.SZ"],
        old_breaks=1,
        new_breaks=0,
    )
    identifier = digest(manifest)
    atomic_write_json(folder / "manifest.json", dict(**manifest, digest=identifier))
    monkeypatch.setattr(
        adjustment_probe,
        "probe_adjustments",
        lambda settings, dates: keys[keys.trade_date.isin(dates)].assign(adj_factor=1.0),
    )
    return s, folder, identifier, cfg


def test_release_and_real_cli_feature_append_use_bound_version(prepared, monkeypatch):
    s, folder, identifier, cfg = prepared
    root = s.paths.processed_data
    raw = s.paths.parquet_store / "adj_factor/year=2026/month=01/data.parquet"
    frozen = file_sha256(raw)
    released = publish_release(s, folder, identifier, "none", TODAY)
    assert released.effective == NEXT
    args = ["--config", str(cfg), "features", "build", "--start-date", NEXT, "--end-date", NEXT]
    assert main(args) == 0
    manifest = read_manifest(root / "features_daily")
    assert manifest["feature_adjustment"]["version"] == released.version
    verify_feature_release(root, NEXT, manifest)
    assert file_sha256(raw) == frozen
    assert FeatureStore(root).read(NEXT, NEXT).logret_sum_3d.iloc[0] == pytest.approx(0.0)
    before = {p: file_sha256(p) for p in (root / "features_daily").rglob("*") if p.is_file()}
    assert main([*args[:-3], THROUGH, "--end-date", THROUGH]) == 2
    monkeypatch.setattr(
        adjustment_probe,
        "probe_adjustments",
        lambda *_: pd.read_parquet(raw).assign(adj_factor=5.0),
    )
    assert main(args) == 2
    assert before == {p: file_sha256(p) for p in before}
    assert file_sha256(raw) == frozen


def test_second_release_preserves_the_previous_close_and_binds_the_next_close(
    prepared, monkeypatch
):
    s, folder, identifier, cfg = prepared
    root, raw = s.paths.processed_data, s.paths.parquet_store
    subsequent = "20260106"
    first_release = publish_release(s, folder, identifier, "none", TODAY)
    args = ["--config", str(cfg), "features", "build"]
    assert main([*args, "--start-date", NEXT, "--end-date", NEXT]) == 0
    prior = read_manifest(root / "features_daily")

    for dataset in ("daily", "adj_factor", "daily_basic", "index_daily", "trade_cal"):
        part = raw / dataset / "year=2026/month=01/data.parquet"
        frame = pd.read_parquet(part)
        column = "cal_date" if dataset == "trade_cal" else "trade_date"
        row = frame.loc[frame[column].eq(NEXT)].assign(**{column: subsequent})
        _put(part, pd.concat([frame, row], ignore_index=True))
    part = root / "universe_daily/year=2026/month=01/data.parquet"
    frame = pd.read_parquet(part)
    _put(part, pd.concat([frame, frame.tail(1).assign(trade_date=subsequent)], ignore_index=True))
    factors = pd.read_parquet(raw / "adj_factor/year=2026/month=01/data.parquet")
    monkeypatch.setattr(
        adjustment_probe,
        "probe_adjustments",
        lambda _, dates: factors[factors.trade_date.isin(dates)].assign(adj_factor=1.0),
    )
    candidate = json.loads((folder / "manifest.json").read_bytes())
    candidate.pop("digest")
    second = folder.with_name("v2")
    patch = factors.loc[factors.trade_date.le(NEXT)].assign(
        source_ts_code="000001.SZ",
        original_source_ts_code="000001.SZ",
        original_factor=lambda frame: frame.adj_factor,
        adj_factor=1.0,
    )
    _put(second / "patch.parquet", patch)
    atomic_write_json(
        second / "evidence.json",
        {
            "raw": {
                "raw/" + p.relative_to(raw).as_posix(): file_sha256(p)
                for p in raw.rglob("*.parquet")
            },
            "sessions": [FIRST, THROUGH, NEXT],
        },
    )
    candidate.update(
        end_date=NEXT,
        row_count=3,
        original_keys=3,
        quoted_rows=3,
        files={p.name: file_sha256(p) for p in second.iterdir()},
    )
    identifier = digest(candidate)
    atomic_write_json(second / "manifest.json", {**candidate, "digest": identifier})
    new_release = publish_release(s, second, identifier, first_release.version, NEXT)

    assert new_release.effective == subsequent
    assert read_manifest(root / "features_daily") == prior
    verify_feature_release(root, NEXT, prior)
    with pytest.raises(DataValidationError, match="stale or incomplete"):
        verify_feature_release(root, subsequent, prior)
    assert main([*args, "--start-date", subsequent, "--end-date", subsequent]) == 0
    latest = read_manifest(root / "features_daily")
    assert latest["feature_adjustment"]["version"] == new_release.version
    verify_feature_release(root, subsequent, latest)


def test_release_rehearsal_cas_hold_and_resume(prepared):
    s, folder, identifier, cfg = prepared
    args = [
        "--config",
        str(cfg),
        "features",
        "adjustment-release",
        "--candidate",
        str(folder),
        "--digest",
        identifier,
        "--expected-active",
        "none",
    ]
    with production_lock(configured_production_lock_path(s.paths.runs)):
        assert main(args) == 3
    assert active_release(s.paths.processed_data) is None
    release = publish_release(s, folder, identifier, "none", TODAY)
    old = release.version
    with pytest.raises(DataValidationError, match="active version changed"):
        publish_release(s, folder, identifier, "none", TODAY)
    hold_release(s, old)
    with pytest.raises(DataValidationError, match="hold"):
        active_release(s.paths.processed_data)
    assert publish_release(s, folder, identifier, old, TODAY).version == old
    (s.paths.processed_data / ROOT).rename(s.paths.processed_data / "missing")
    with pytest.raises(DataValidationError, match="disappeared"):
        active_release(s.paths.processed_data)


@pytest.mark.parametrize("mutation", ["evidence", "candidate", "raw", "cutoff", "partial"])
def test_rejected_candidate_leaves_no_active_release(prepared, mutation):
    s, folder, identifier, _ = prepared
    if mutation == "evidence":
        (folder / "evidence.json").write_text("{}")
    if mutation == "candidate":
        identifier = "0" * 64
    if mutation == "raw":
        p = s.paths.parquet_store / "adj_factor/year=2026/month=01/data.parquet"
        _put(p, pd.read_parquet(p).assign(adj_factor=1.0))
    if mutation == "partial":
        p = folder / "patch.parquet"
        _put(p, pd.read_parquet(p).iloc[:1])
        m = json.loads((folder / "manifest.json").read_bytes())
        m.pop("digest")
        m["row_count"] = 1
        m["files"][p.name] = file_sha256(p)
        identifier = digest(m)
        atomic_write_json(folder / "manifest.json", dict(**m, digest=identifier))
    with pytest.raises(DataValidationError):
        publish_release(s, folder, identifier, "none", NEXT if mutation == "cutoff" else TODAY)
    assert not (s.paths.processed_data / ROOT).exists()


def test_redirected_raw_cannot_be_used_for_activated_feature_output(prepared, tmp_path):
    s, folder, identifier, _ = prepared
    publish_release(s, folder, identifier, "none", TODAY)
    builder = FeatureBuilder(
        ParquetDataStore(tmp_path / "other"),
        UniverseStore(s.paths.processed_data),
        FeatureStore(s.paths.processed_data),
        s,
    )
    with pytest.raises(DataValidationError, match="alternate raw"):
        builder.build(NEXT, NEXT)


def test_interrupted_first_deployment_stays_on_hold_and_can_resume(prepared, monkeypatch):
    from ashare_quant.features import adjustment_release

    s, folder, identifier, cfg = prepared
    old_write = adjustment_release.atomic_write_json

    def fail_marker(path, value):
        if path.name == "_feature_adjustment_required.json":
            raise OSError("disk full")
        old_write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(adjustment_release, "atomic_write_json", fail_marker)
        with pytest.raises(OSError, match="disk full"):
            publish_release(s, folder, identifier, "none", TODAY)
    pointer = s.paths.processed_data / ROOT / "active.json"
    state = json.loads(pointer.read_bytes())
    assert state["state"] == "hold"
    version = state["version"]
    with pytest.raises(DataValidationError, match="hold"):
        active_release(s.paths.processed_data)
    argv = [
        "--config",
        str(cfg),
        "features",
        "adjustment-release",
        "--expected-active",
        version,
        "--restore",
    ]
    assert main([*argv, "../escape"]) == 2
    assert main([*argv, version]) == 0
    assert active_release(s.paths.processed_data).version == version
    hold_release(s, version)
    path = s.paths.parquet_store / "adj_factor/year=2026/month=01/data.parquet"
    _put(path, pd.read_parquet(path).assign(adj_factor=2.0))
    assert main([*argv, version]) == 2
    assert json.loads(pointer.read_bytes()) == state
