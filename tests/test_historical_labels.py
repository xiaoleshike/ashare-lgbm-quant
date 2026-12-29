"""Real frozen observation reader and H60 label builder, synthetic market and receipt."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
from tests.test_adjustment_guard import _sealed
from tests.test_performance_observation import automatic_observation_fixture

from ashare_quant.cli import main
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.features import adjustments as adj
from ashare_quant.monitoring import historical_label_sources as sources
from ashare_quant.monitoring import historical_labels as labels
from ashare_quant.orchestration.lock import (
    ProductionLockError,
    production_lock,
    production_snapshot,
)
from ashare_quant.utils.manifest import atomic_write_json, config_hash, file_sha256


def _json(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def case(tmp_path, monkeypatch, request):
    service, sessions, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    scenario = getattr(request, "param", None)
    horizon = scenario if isinstance(scenario, int) else 60
    days = list(sessions[: horizon + 2])
    day = days[-1]
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    reports = tmp_path / "reports"
    config = tmp_path / "config.yaml"
    dates = pd.date_range(days[0], day).strftime("%Y%m%d")
    calendar = pd.DataFrame(
        {"cal_date": dates, "is_open": dates.isin(days).astype(int), "exchange": "SSE"}
    )
    keys = pd.DataFrame(
        [(d, k) for d in days for k in ("000001.SZ", "000002.SZ")], columns=adj.KEYS
    )
    factors = keys.assign(adj_factor=1.0)
    broken = days[min(25, horizon // 2)]
    factors.loc[(keys.ts_code == "000001.SZ") & (keys.trade_date == broken), "adj_factor"] = 2.0
    daily = keys.assign(
        open=10.0, high=11.0, low=9.0, close=10.0, pre_close=10.0, vol=20.0, amount=50.0
    )
    daily.loc[(keys.ts_code == "000002.SZ") & (keys.trade_date == day), "open"] = (
        11.0 if horizon == 60 else 9.0
    )
    if scenario == "missing_exit":
        daily = daily.loc[~((daily.ts_code == "000002.SZ") & (daily.trade_date == day))]
    frames = {
        "daily": daily,
        "adj_factor": factors,
        "trade_cal": calendar,
        "stk_limit": keys.assign(up_limit=12.0, down_limit=8.0),
        "universe": keys.assign(
            in_base_universe=True,
            is_suspended=False,
            can_buy=True,
            can_sell=True,
            is_limit_up=False,
            is_limit_down=False,
        ),
        "index_daily": pd.DataFrame(
            {"trade_date": days, "ts_code": "000300.SH", "open": 100.0, "close": 100.0}
        ),
    }
    for name, table in frames.items():
        folder = processed / "universe_daily" if name == "universe" else raw / name
        table.to_parquet(folder / "year=2024/month=01/data.parquet", index=False)
    cfg = service.label_settings
    cfg = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(
                update={
                    "runs": tmp_path / "runs",
                    "parquet_store": raw,
                    "processed_data": processed,
                    "reports": reports,
                    "paper_trading": tmp_path / "paper",
                }
            )
        }
    )
    service.label_settings = cfg
    observed = service.run(day)
    cfg.paths.runs.mkdir(exist_ok=True)
    (cfg.paths.runs / ".production.lock").touch()
    folder = tmp_path / "stage"
    folder.mkdir()
    whole = adj.source_rows(
        daily.assign(source_ts_code=daily.ts_code),
        factors.assign(source_ts_code=factors.ts_code),
        days,
    )
    parent = whole[whole.trade_date < day]
    parent.to_parquet(folder / "parent.parquet", index=False)
    scope = parent[parent.ts_code.eq("000001.SZ")]
    scope.assign(
        original_factor=scope.adj_factor,
        original_source_ts_code=scope.source_ts_code,
        adj_factor=1.0,
    ).to_parquet(folder / "patch.parquet", index=False)
    atomic_write_json(folder / "evidence.json", {"fixture": True})
    mapping = SecurityIdentityResolver.from_path(cfg.security_identity.mapping_path).mapping_hash
    candidate = _sealed(
        dict(
            policy=adj.POLICY,
            mapping_hash=mapping,
            start_date=days[0],
            end_date=days[-2],
            files={n: file_sha256(folder / n) for n in ("patch.parquet", "evidence.json")},
        )
    )
    atomic_write_json(folder / "candidate.json", candidate)
    version = _sealed(
        dict(
            schema_version=1,
            policy=adj.POLICY,
            mapping_hash=mapping,
            candidate=candidate["digest"],
            effective_from=day,
            start=days[0],
            through=days[-2],
            sessions=adj.session_hashes(parent),
            files={p.name: file_sha256(p) for p in folder.iterdir()},
        )
    )
    atomic_write_json(folder / "manifest.json", version)
    v = version["digest"]
    release = processed / adj.ROOT / "versions" / v
    release.parent.mkdir(parents=True)
    folder.rename(release)
    receipt = reports / day / "closed_loop/run/manifest.json"
    receipt.parent.mkdir(parents=True)
    proof = _sealed(
        dict(
            start=day,
            end=day,
            version=v,
            effective_from=day,
            probed=[day],
            mapping_hash=mapping,
            observed=adj.session_hashes(whole[whole.trade_date == day]),
        )
    )
    feature = {
        "config_hash": config_hash(config),
        "requested_start_date": day,
        "requested_end_date": day,
        "feature_adjustment": proof,
    }
    atomic_write_json(
        receipt,
        {
            "stages": [
                {
                    "name": "features_build",
                    "status": "success",
                    "metrics": {"artifact_manifest": feature},
                }
            ]
        },
    )

    def publication(**kwargs):
        assert kwargs["as_of"] == day and kwargs["expected_run_id"] == "run"
        return {"run_id": "run"}

    monkeypatch.setattr(sources, "validate_production_publication", publication)
    # Exercise the real partition reader on the cutoff, not a hand-fed tail.
    for name in ("daily", "adj_factor"):
        leaf = raw / name / "year=2024" / f"month={day[4:6]}"
        if day[:6] == days[0][:6]:
            continue
        leaf.mkdir()
        table = frames[name]
        table[table.trade_date == day].to_parquet(leaf / "data.parquet", index=False)
        table[table.trade_date != day].to_parquet(
            raw / name / "year=2024/month=01/data.parquet", index=False
        )
    pins = sources.LabelPins(
        day, "run", file_sha256(receipt), file_sha256(observed.manifest_path), v
    )
    return SimpleNamespace(
        cfg=cfg,
        config=config,
        pins=pins,
        observed=observed.output_dir,
        release=release,
        receipt=receipt,
        raw=raw,
    )


def _publish(case):
    return labels.publish_comparison(case.cfg, case.config, case.pins)


def test_writer_blocks_capture(case):
    with (
        production_lock(case.cfg.paths.runs / ".production.lock"),
        pytest.raises(ProductionLockError),
    ):
        _publish(case)


def test_real_reader_and_cli_rebuild_without_mutable_sources(case, monkeypatch, capsys):
    monkeypatch.setattr("ashare_quant.cli.load_settings", lambda *_: case.cfg)
    c = case
    original = {p: file_sha256(p) for p in c.observed.rglob("*") if p.is_file()}
    args = ["--config", str(c.config), "monitor"]
    capsys.readouterr()
    assert (
        main(
            [
                *args,
                "historical-label-compare",
                "--as-of",
                c.pins.as_of,
                "--run-id",
                "run",
                "--receipt-sha256",
                c.pins.receipt_sha256,
                "--observation-manifest-sha256",
                c.pins.observation_manifest_sha256,
                "--release-version",
                c.pins.release_version,
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    out = _publish(c)
    assert str(out) == result["artifact"]
    summary = _json(out / "summary.json")
    assert summary["prediction_keys"] == 4 and summary["recovered_keys"] == 2
    assert summary["recovered_securities"] == 1 and summary["candidate_counts"] == {"available": 2}
    assert summary["rank_population_original"] == 1 and summary["rank_population_candidate"] == 2
    assert not any(summary[k] for k in labels.SCOPE if k.endswith("authorized"))
    assert out.parent == c.cfg.paths.reports / "research_historical_labels"
    assert len(pd.read_parquet(out / "prediction_links.parquet")) == 4
    full = pd.read_parquet(out / "cross_section.parquet")
    assert full.candidate_future_rank_pct.tolist() == [0.5, 1.0]
    assert full.original_future_excess_ret.isna().sum() == 1
    c.raw.rename(c.raw.with_name("offline"))
    assert (
        main(
            [
                *args,
                "historical-label-validate",
                "--artifact",
                str(out),
                "--manifest-sha256",
                result["manifest_sha256"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["validation"] == "PASS"
    assert all(file_sha256(p) == h for p, h in original.items())


@pytest.mark.parametrize("case", ["missing_exit"], indirect=True)
def test_missing_quote_stays_unavailable(case):
    out = _publish(case)
    table = pd.read_parquet(out / "cross_section.parquet").set_index("ts_code")
    absent = table.loc["000002.SZ"]
    assert absent.original_status == absent.candidate_status == "missing_exit_price"
    assert pd.isna(absent.candidate_future_excess_ret)
    assert pd.isna(absent.candidate_future_rank_pct)


def test_full_cross_section_before_model_projection(case):
    with production_snapshot(case.cfg.paths.runs):
        data = sources.load_inputs(case.cfg, case.config, case.pins, None)
    sub = data.keys[data.keys.ts_code == "000001.SZ"]
    frames = data.frames.copy()
    frames["labels"] = frames["labels"][frames["labels"].ts_code == "000001.SZ"]
    tables, summary = labels._compare(replace(data, keys=sub, frames=frames), case.cfg.labels)
    assert summary["prediction_securities"] == 1 and summary["rank_population_candidate"] == 2
    assert tables["cross_section.parquet"].candidate_future_rank_pct.tolist() == [0.5, 1.0]


def test_sealed_version_and_parent_pins(case):
    for key in ("receipt_sha256", "release_version", "observation_manifest_sha256"):
        with pytest.raises(DataValidationError):
            labels.publish_comparison(case.cfg, case.config, replace(case.pins, **{key: "0" * 64}))
    payload = _json(case.receipt)
    feature = payload["stages"][0]["metrics"]["artifact_manifest"]
    feature["feature_adjustment"]["start"] = "20991231"
    atomic_write_json(case.receipt, payload)
    with pytest.raises(DataValidationError, match="sealed feature"):
        labels.publish_comparison(
            case.cfg, case.config, replace(case.pins, receipt_sha256=file_sha256(case.receipt))
        )


@pytest.mark.parametrize(
    "name", ["cross_section.parquet", "prediction_links.parquet", sources.TAIL]
)
def test_rehashed_tampering_fails_business_reconstruction(case, name):
    out = _publish(case)
    table = pd.read_parquet(out / name)
    table.iloc[:-1].to_parquet(out / name, index=False)
    m = out / "manifest.json"
    manifest = _json(m)
    manifest["artifact_hashes"][name] = file_sha256(out / name)
    atomic_write_json(m, manifest)
    with pytest.raises(DataValidationError, match="table differs|quote session"):
        labels.validate_comparison(case.cfg, case.config, out, file_sha256(m))


def test_parent_evidence_is_checked_even_after_publication(case):
    out = _publish(case)
    manifest = file_sha256(out / "manifest.json")
    p = case.observed / "sources/adj_factor.parquet"
    p.write_bytes(b"changed")
    with pytest.raises(DataValidationError, match="source hash"):
        labels.validate_comparison(case.cfg, case.config, out, manifest)


def test_reject_release_changes_and_nonmatching_tail(case):
    path = case.raw / "daily/year=2024" / f"month={case.pins.as_of[4:6]}" / "data.parquet"
    daily = pd.read_parquet(path)
    daily.assign(close=12.0).to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="quote session"):
        _publish(case)
    (case.release / "patch.parquet").write_bytes(b"changed")
    with pytest.raises(DataValidationError, match="missing or changed"):
        _publish(case)
