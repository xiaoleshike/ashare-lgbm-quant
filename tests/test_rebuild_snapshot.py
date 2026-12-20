from __future__ import annotations

import pandas as pd
import pytest

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features.rebuild import REGISTERED
from ashare_quant.features.rebuild_snapshot import load_rebuild, seal_rebuild
from ashare_quant.features.storage import FeatureStore
from ashare_quant.universe.storage import UNIVERSE_COLUMNS, UniverseStore

DAYS = ["20240131", "20240201"]
BINDINGS = dict.fromkeys(("source", "release", "inputs", "outputs", "config", "producer"), "0" * 64)


def write_fixture(root):
    keys = {"trade_date": DAYS, "ts_code": ["000001.SZ"] * 2}
    features = pd.DataFrame({**keys, **dict.fromkeys(REGISTERED, [1.0, float("nan")])})
    universe = pd.DataFrame(
        {
            **dict.fromkeys(UNIVERSE_COLUMNS, False),
            **keys,
            "list_days": 50,
            "lifecycle_state": [None, "ACTIVE"],
            "is_ordinary_suspended": [None, False],
            "is_listing_suspended": [None, False],
            "is_terminal": [None, False],
            "in_model_universe": True,
            "in_base_universe": True,
        }
    )
    FeatureStore(root).write(features)
    UniverseStore(root).write(universe)


def test_rebuild_requires_matching_lineage_dates_and_children(tmp_path):
    write_fixture(tmp_path)
    with pytest.raises(DataValidationError, match="bindings"):
        seal_rebuild(tmp_path, DAYS, {})
    identity = seal_rebuild(tmp_path, DAYS, BINDINGS)
    meta = load_rebuild(tmp_path, identity, DAYS, BINDINGS)
    assert meta["checks"]["missing_lifecycle_sessions"] == DAYS[:1]
    assert meta["checks"]["universe_errors"]
    assert meta["checks"]["daily_model_rows"] == dict.fromkeys(DAYS, 1)
    with pytest.raises(DataValidationError, match="sealed"):
        seal_rebuild(tmp_path, DAYS, BINDINGS)
    with pytest.raises(DataValidationError):
        load_rebuild(tmp_path, identity, DAYS, {**BINDINGS, "release": "1" * 64})
    with pytest.raises(DataValidationError):
        load_rebuild(tmp_path, identity, DAYS[:1], BINDINGS)
    child = next((tmp_path / "universe_daily").rglob("*.parquet"))
    child.write_bytes(child.read_bytes() + b"x")
    with pytest.raises(DataValidationError, match="changed"):
        load_rebuild(tmp_path, identity, DAYS, BINDINGS)


@pytest.mark.parametrize(
    "case", ["feature", "date", "lifecycle", "model", "infinite", "extra", "null_key"]
)
def test_rebuild_rejects_incomplete_or_inconsistent_inputs(tmp_path, case):
    write_fixture(tmp_path)
    p = (
        tmp_path
        / ("universe_daily" if case in ("lifecycle", "model") else "features_daily")
        / "year=2024/month=02/data.parquet"
    )
    f = pd.read_parquet(p)
    if case == "feature":
        f = f.drop(columns=REGISTERED[0])
    if case == "date":
        f["trade_date"] = "20240202"
    if case == "lifecycle":
        f["is_terminal"] = None
    if case == "model":
        f["is_st"] = True
    if case == "null_key":
        f["ts_code"] = None
    if case == "infinite":
        f[REGISTERED[1]] = float("inf")
    if case == "extra":
        (tmp_path / "another").write_text("x")
    f.to_parquet(p, index=False)
    with pytest.raises(DataValidationError):
        seal_rebuild(tmp_path, DAYS, BINDINGS)
    assert not (tmp_path / "manifest.json").exists()
