"""No prospective observation may treat missing Universe evidence as exclusion."""

import json

import pandas as pd
import pytest
from tests.test_performance_observation import automatic_observation_fixture

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.monitoring.performance.loader import load_observation_sources
from ashare_quant.monitoring.performance_observation import label_inputs
from ashare_quant.monitoring.performance_observation.storage import (
    observation_source_identity,
    source_content_hash,
)
from ashare_quant.utils.manifest import atomic_write_json


def _universe(root):
    return root / "processed/universe_daily/year=2024/month=01/data.parquet"


@pytest.mark.parametrize(
    ("position", "role", "defect"),
    [
        (0, "signal", "day"),
        (1, "entry", "day"),
        (6, "exit", "day"),
        (1, "entry", "key"),
        (6, "exit", "key"),
        (1, "entry", "in_base_universe"),
        (6, "exit", "is_suspended"),
    ],
)
def test_required_universe_coverage_precedes_label_build(
    tmp_path, monkeypatch, position, role, defect
):
    service, dates, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    path = _universe(tmp_path)
    universe = pd.read_parquet(path)
    day = dates[position]
    mask = universe.trade_date.eq(day)
    if defect != "day":
        mask &= universe.ts_code.eq("000002.SZ")
    assert mask.any()
    if defect in {"key", "day"}:
        universe = universe.loc[~mask]
    else:
        universe[defect] = universe[defect].astype("boolean")
        universe.loc[mask, defect] = pd.NA
    universe.to_parquet(path, index=False)
    original = file_sha256(path)
    monkeypatch.setattr(
        label_inputs, "build_label_frame", lambda *_: pytest.fail("label build reached")
    )
    with pytest.raises(DataValidationError, match=f"UNIVERSE_COVERAGE.*{role}.*{day}"):
        service.run(dates[6])
    assert file_sha256(path) == original
    assert not (service.reports_root / "performance_observation" / dates[6]).exists()


def test_explicit_exclusion_is_not_a_missing_input(tmp_path, monkeypatch):
    service, dates, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    path = _universe(tmp_path)
    universe = pd.read_parquet(path)
    # No label in this batch consumes the intermediate session's Universe.
    universe = universe.loc[universe.trade_date.ne(dates[3])].copy()
    universe.loc[
        universe.trade_date.eq(dates[6]) & universe.ts_code.eq("000002.SZ"),
        "in_base_universe",
    ] = False
    universe.to_parquet(path, index=False)
    result = service.run(dates[6])
    assert result.observation_rows == 6
    rows = load_observation_sources(service.reports_root, dates[6]).observations
    excluded = rows[rows.ts_code.eq("000002.SZ")]
    assert len(excluded) == 3
    assert excluded.label_status.eq("exit_not_in_base_universe").all()
    assert excluded.future_excess_ret.isna().all()


def test_later_horizon_gap_blocks_only_new_publication_until_repaired(tmp_path, monkeypatch):
    service, dates, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    first = service.run(dates[6])
    sealed = {p: file_sha256(p) for p in first.output_dir.rglob("*") if p.is_file()}
    path = _universe(tmp_path)
    universe = pd.read_parquet(path)
    universe.loc[universe.trade_date.ne(dates[11])].to_parquet(path, index=False)
    assert service.run(dates[7]).observation_rows == 0
    with pytest.raises(DataValidationError, match=f"UNIVERSE_COVERAGE.*exit.*{dates[11]}"):
        service.run(dates[11])
    assert not (first.output_dir.parent / dates[11]).exists()
    universe.to_parquet(path, index=False)
    assert service.run(dates[11]).observation_rows == 4
    assert service.run(dates[11]).idempotent
    assert len(load_observation_sources(service.reports_root, dates[11]).observations) == 10
    assert all(file_sha256(p) == digest for p, digest in sealed.items())


def test_rehashed_universe_gap_rejected_by_formal_consumer(tmp_path, monkeypatch):
    service, dates, _ = automatic_observation_fixture(tmp_path, monkeypatch)
    result = service.run(dates[6])
    path = result.output_dir / "sources/universe.parquet"
    universe = pd.read_parquet(path)
    broken = universe.loc[universe.trade_date.ne(dates[1])]
    broken.to_parquet(path, index=False)
    m = json.loads(result.manifest_path.read_text())
    m["source_file_hashes"]["universe"] = file_sha256(path)
    m["label_generation"]["input_hashes"]["universe"] = source_content_hash(broken)
    m["source_identity_hash"] = observation_source_identity(m)
    atomic_write_json(result.manifest_path, m)
    with pytest.raises(DataValidationError, match=f"UNIVERSE_COVERAGE.*entry.*{dates[1]}"):
        load_observation_sources(service.reports_root, dates[6])
