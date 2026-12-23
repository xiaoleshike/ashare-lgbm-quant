from __future__ import annotations

import json
from datetime import datetime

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
    return _inputs(tmp_path, monkeypatch, START)


def _inputs(tmp_path, monkeypatch, history_start):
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
    full = pd.date_range(history_start, NEXT).strftime("%Y%m%d")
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
        start_date=history_start,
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


@pytest.fixture
def close_case(tmp_path, monkeypatch):
    s, folder, identifier, cfg = _inputs(tmp_path, monkeypatch, feature_history_start(THROUGH))
    release = publish_release(s, folder, identifier, "none", THROUGH)
    lock = configured_production_lock_path(s.paths.runs)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.touch()
    args = ["--config", str(cfg), "features"]
    cmd = [*args, "adjustment-close", "--as-of", THROUGH, "--expected-active", release.version]
    build = [*args, "build", "--start-date", THROUGH, "--end-date", THROUGH]
    return s, release, cmd, build


def _clock(monkeypatch, at="2026-01-02T19:04:00+08:00"):
    monkeypatch.setattr(
        "ashare_quant.features.adjustment_close._now", lambda: datetime.fromisoformat(at)
    )


def _preview(cmd, capsys):
    capsys.readouterr()
    assert main(cmd) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "PREVIEW" and result["as_of"] == THROUGH
    return [*cmd, "--apply-preview-sha256", result["preview_sha256"]]


def test_close_permit_isolated_one_session_and_normal_next_day(close_case, monkeypatch, capsys):
    s, release, cmd, build = close_case
    root = s.paths.processed_data
    pointer = (root / ROOT / "active.json").read_bytes()
    identity = file_sha256(release.folder / "manifest.json")
    assert main(build) == 2
    _clock(monkeypatch)
    apply = _preview(cmd, capsys)
    assert main(build) == 2
    assert main(apply) == 0
    permit = root / ROOT / "close_permits" / f"{THROUGH}.json"
    receipt = json.loads(permit.read_bytes())
    assert receipt["issued_at"].startswith("2026-01-02T19:04:00")
    assert main(apply) == 2
    assert main([*build[:-1], NEXT]) == 2
    assert main(build) == 0
    prior = read_manifest(root / "features_daily")
    proof = prior["feature_adjustment"]
    assert proof["close_permit"] == receipt["receipt_sha256"]
    assert proof["version"] == release.version and proof["effective_from"] == NEXT
    assert proof["probed"] == [FIRST, THROUGH]
    assert proof["observed"] == {THROUGH: release.metadata["sessions"][THROUGH]}
    assert FeatureStore(root).read(THROUGH, THROUGH).ret_1d.iloc[0] == pytest.approx(0)
    verify_feature_release(root, THROUGH, prior)
    assert main(build) == 2
    data = permit.read_bytes()
    atomic_write_json(permit, {**receipt, "issued_at": "2026-01-01T19:00:00+08:00"})
    with pytest.raises(DataValidationError):
        verify_feature_release(root, THROUGH, prior)
    permit.write_bytes(data)
    _clock(monkeypatch, "2026-01-05T19:04:00+08:00")
    assert main([*build[:-3], NEXT, "--end-date", NEXT]) == 0
    latest = read_manifest(root / "features_daily")
    verify_feature_release(root, NEXT, latest)
    assert "close_permit" not in latest["feature_adjustment"]
    assert active_release(root).version == release.version
    assert file_sha256(release.folder / "manifest.json") == identity
    assert (root / ROOT / "active.json").read_bytes() == pointer


@pytest.mark.parametrize("at", ["2026-01-02T18:29:59+08:00", "2026-01-03T19:00:00+08:00"])
def test_close_will_not_backdate_or_use_unready_data(close_case, monkeypatch, at):
    s, release, cmd, build = close_case
    _clock(monkeypatch, at)
    assert main(cmd) == 2
    assert main(build) == 2
    assert not (s.paths.processed_data / ROOT / "close_permits").exists()


@pytest.mark.parametrize(
    "problem",
    ["lock", "partial", "feature", "raw", "remote", "version", "digest", "expired", "hold"],
)
def test_close_rechecks_before_apply(close_case, problem, monkeypatch, capsys):
    s, release, cmd, build = close_case
    _clock(monkeypatch)
    apply = _preview(cmd, capsys)
    if problem == "lock":
        with production_lock(configured_production_lock_path(s.paths.runs)):
            assert main(apply) == 3
    else:
        if problem == "partial":
            (s.paths.reports / THROUGH).mkdir()
            (s.paths.reports / THROUGH / "ranking.csv").touch()
        elif problem == "feature":
            _put(
                s.paths.processed_data / "features_daily/year=2026/month=01/data.parquet",
                pd.DataFrame({"trade_date": [THROUGH]}),
            )
        elif problem == "raw":
            part = s.paths.parquet_store / "daily/year=2026/month=01/data.parquet"
            _put(part, pd.read_parquet(part).assign(close=11.0))
        elif problem == "remote":
            monkeypatch.setattr(
                adjustment_probe,
                "probe_adjustments",
                lambda *_: pd.DataFrame(columns=["trade_date", "ts_code", "adj_factor"]),
            )
        elif problem == "version":
            apply[-3] = "a" * 64
        elif problem == "digest":
            apply[-1] = "b" * 64
        elif problem == "expired":
            _clock(monkeypatch, "2026-01-03T00:00:00+08:00")
        elif problem == "hold":
            hold_release(s, release.version)
        assert main(apply) == 2
    assert not (s.paths.processed_data / ROOT / "close_permits").exists()


def test_close_rechecks_at_consumption(close_case, monkeypatch, capsys):
    s, release, cmd, build = close_case
    _clock(monkeypatch)
    assert main(_preview(cmd, capsys)) == 0
    _clock(monkeypatch, "2026-01-03T00:00:01+08:00")
    assert main(build) == 2
    _clock(monkeypatch)
    (s.paths.reports / THROUGH).mkdir()
    (s.paths.reports / THROUGH / "production_summary.json").touch()
    assert main(build) == 2
    assert not (s.paths.processed_data / "features_daily").exists()


def test_close_production_stage_uses_receipt_without_relocking(close_case, monkeypatch, capsys):
    from pathlib import Path

    from ashare_quant.orchestration.production import ProductionDailyStageExecutor

    s, release, cmd, build = close_case
    _clock(monkeypatch)
    assert main(_preview(cmd, capsys)) == 0
    root = s.paths.processed_data
    executor = ProductionDailyStageExecutor(
        settings=s,
        config_path=Path(cmd[1]),
        raw_store=ParquetDataStore(s.paths.parquet_store),
        universe_store=UniverseStore(root),
        feature_store=FeatureStore(root),
    )
    with production_lock(configured_production_lock_path(s.paths.runs), command="fixture"):
        result = executor(tuple(build[2:]))
    assert result.status == "success"
    saved = read_manifest(root / "features_daily")
    assert result.metrics["artifact_manifest"]["feature_adjustment"] == saved["feature_adjustment"]
    verify_feature_release(root, THROUGH, saved)
    with pytest.raises(DataValidationError, match="missing close provenance"):
        verify_feature_release(root, THROUGH, {**saved, "feature_adjustment": None})
    with pytest.raises(DataValidationError, match="missing close provenance"):
        verify_feature_release(
            root, THROUGH, {**saved, "requested_start_date": FIRST, "feature_adjustment": None}
        )
    without_receipt = dict(saved["feature_adjustment"])
    del without_receipt["close_permit"], without_receipt["digest"]
    without_receipt["digest"] = digest(without_receipt)
    with pytest.raises(DataValidationError, match="missing close provenance"):
        verify_feature_release(root, THROUGH, {**saved, "feature_adjustment": without_receipt})
    receipt = root / ROOT / "close_permits" / f"{THROUGH}.json"
    record = json.loads(receipt.read_bytes())
    record["proposal"]["version"] = "a" * 64
    record["preview_sha256"] = digest(record["proposal"])
    del record["receipt_sha256"]
    record["receipt_sha256"] = digest(record)
    atomic_write_json(receipt, record)
    with pytest.raises(DataValidationError, match="invalid close permit scope"):
        verify_feature_release(root, THROUGH, saved)


def test_next_close_cannot_skip_stripped_permit(close_case, monkeypatch, capsys):
    s, release, cmd, build = close_case
    _clock(monkeypatch)
    assert main(_preview(cmd, capsys)) == 0
    assert main(build) == 0
    directory = s.paths.processed_data / "features_daily"
    prior = read_manifest(directory)
    del prior["feature_adjustment"]
    atomic_write_json(directory / "_manifest.json", prior)
    _clock(monkeypatch, "2026-01-05T19:04:00+08:00")
    assert main([*build[:-3], NEXT, "--end-date", NEXT]) == 2
    assert FeatureStore(s.paths.processed_data).read(NEXT, NEXT).empty


def test_close_probe_must_still_match_at_build(close_case, monkeypatch, capsys):
    s, release, cmd, build = close_case
    _clock(monkeypatch)
    assert main(_preview(cmd, capsys)) == 0
    monkeypatch.setattr(
        adjustment_probe,
        "probe_adjustments",
        lambda *_: release.patch()[["ts_code", "trade_date", "adj_factor"]].assign(adj_factor=4.0),
    )
    assert main(build) == 2
    assert not (s.paths.processed_data / "features_daily").exists()
