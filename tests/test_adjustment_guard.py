"""Production adjustment continuity across releases and incremental daily updates."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
from tests.test_freshness import AS_OF, freshness_fixture

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.features import adjustment_probe, adjustments
from ashare_quant.utils.manifest import (
    atomic_write_json,
    file_sha256,
    manifest_path,
    read_manifest,
)

START, THROUGH, FIRST, NEXT, LAST = "20240104", "20240105", "20240108", "20240109", "20240110"
DAYS = [START, THROUGH, FIRST, NEXT, LAST]
CODE, OTHER = "000001.SZ", "000002.SZ"


def _inputs(end=LAST):
    days = [d for d in DAYS if d <= end]
    keys = pd.DataFrame(
        [(d, code) for d in days for code in (CODE, OTHER)], columns=adjustments.KEYS
    )
    keys["source_ts_code"] = keys.ts_code
    prices = keys.assign(close=10.0, pre_close=10.0)
    # The unquoted security retains its factor. A subsequent quote is checked
    # against the previous quotation, not the intervening calendar date.
    prices = prices[~(prices.trade_date.eq(FIRST) & prices.ts_code.eq(OTHER))]
    factors = keys.assign(adj_factor=1.0)
    factors.loc[factors.trade_date.eq(START) & factors.ts_code.eq(CODE), "adj_factor"] = 2.0
    dates = pd.date_range(START, end).strftime("%Y%m%d")
    calendar = pd.DataFrame({"cal_date": dates, "is_open": dates.isin(days).astype(int)})
    return {"trade_cal": calendar.assign(exchange="SSE"), "daily": prices, "adj_factor": factors}


def _sealed(payload):
    return {**payload, "digest": adjustments.digest(payload)}


@pytest.fixture
def guard(tmp_path, monkeypatch):
    service = freshness_fixture(tmp_path)
    settings = service.settings
    root = service.feature_store.root / adjustments.ROOT
    folder = tmp_path / "staging"
    folder.mkdir()
    history = _inputs(THROUGH)
    parent = adjustments.source_rows(history["daily"], history["adj_factor"], DAYS[:2])
    assert adjustments.breaks(parent).values.tolist() == [[THROUGH, CODE]]
    parent.to_parquet(folder / "parent.parquet", index=False)
    selected = history["adj_factor"].query("ts_code == @CODE").copy()
    patch = selected.assign(
        original_factor=selected.adj_factor,
        original_source_ts_code=selected.source_ts_code,
        adj_factor=1.0,
    )
    patch.to_parquet(folder / "patch.parquet", index=False)
    atomic_write_json(folder / "evidence.json", {"fixture": True})
    mapping = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
    candidate = _sealed(
        dict(
            policy=adjustments.POLICY,
            mapping_hash=mapping.mapping_hash,
            start_date=START,
            end_date=THROUGH,
            files={
                p.name: file_sha256(p) for p in [folder / "patch.parquet", folder / "evidence.json"]
            },
        )
    )
    atomic_write_json(folder / "candidate.json", candidate)
    manifest = _sealed(
        dict(
            schema_version=1,
            policy=adjustments.POLICY,
            mapping_hash=mapping.mapping_hash,
            candidate=candidate["digest"],
            effective_from=FIRST,
            start=START,
            through=THROUGH,
            sessions=adjustments.session_hashes(parent),
            files={p.name: file_sha256(p) for p in folder.iterdir()},
        )
    )
    atomic_write_json(folder / "manifest.json", manifest)
    version = manifest["digest"]
    (root / "versions").mkdir(parents=True)
    folder.rename(root / "versions" / version)
    atomic_write_json(root / "active.json", {"state": "active", "version": version})
    release = adjustments.active_release(service.feature_store.root)
    calls = []

    def provider(config, dates):
        assert config is settings
        calls.append(dates)
        return _remote(dates)

    monkeypatch.setattr(adjustment_probe, "probe_adjustments", provider)
    return SimpleNamespace(release=release, settings=settings, service=service, calls=calls)


def _remote(dates):
    rows = _inputs()["adj_factor"]
    return rows.loc[rows.trade_date.isin(dates), adjustments.KEYS].assign(adj_factor=1.0).iloc[::-1]


def _apply(g, data, start=FIRST, end=FIRST, previous=None, probe=True):
    return adjustments.apply_release(
        g.release, g.settings, data, START, start, end, previous=previous, probe=probe
    )


def _manifest(proof):
    return dict(
        requested_start_date=proof["start"],
        requested_end_date=proof["end"],
        feature_adjustment=proof,
    )


def test_release_retries_and_appends_keep_history_and_factor_only_keys(guard):
    first = _inputs(FIRST)
    original = first["adj_factor"]
    previous = _manifest(_apply(guard, first))
    assert original.adj_factor.max() == 2
    assert first["adj_factor"].adj_factor.eq(1).all()
    assert len(first["adj_factor"]) == len(original)
    retry = _apply(guard, _inputs(FIRST), previous=previous)
    assert retry == previous["feature_adjustment"]
    later = _inputs()
    new = _apply(guard, later, NEXT, LAST, previous)
    assert guard.calls == [(THROUGH, FIRST), (THROUGH, FIRST), (THROUGH, FIRST, NEXT, LAST)]
    assert set(new["observed"]) == {FIRST, NEXT, LAST}
    assert new["observed"][FIRST] == retry["observed"][FIRST]
    pd.testing.assert_frame_equal(
        later["adj_factor"].loc[later["adj_factor"].trade_date.le(FIRST)],
        first["adj_factor"],
        check_exact=True,
    )
    with pytest.raises(DataValidationError, match="backdate"):
        _apply(guard, _inputs(FIRST), previous=_manifest(new))


@pytest.mark.parametrize("dataset", ["daily", "adj_factor"])
@pytest.mark.parametrize("error", ["duplicate", "missing day", "invalid value", "missing code"])
def test_incomplete_source_rejected(dataset, error):
    data = _inputs()
    frame = data[dataset]
    if error == "duplicate":
        data[dataset] = pd.concat([frame, frame.iloc[:1]])
    elif error == "missing day":
        data[dataset] = frame.loc[frame.trade_date.ne(THROUGH)]
    elif error == "invalid value":
        frame.loc[0, "adj_factor" if dataset == "adj_factor" else "pre_close"] = float("nan")
    else:
        frame.loc[0, "source_ts_code"] = None
    with pytest.raises(DataValidationError, match="FEATURE_ADJUSTMENT"):
        adjustments.source_rows(data["daily"], data["adj_factor"], DAYS)


def test_missing_factor_on_still_covered_day_is_rejected():
    data = _inputs()
    with pytest.raises(DataValidationError, match="missing its factor"):
        adjustments.source_rows(data["daily"], data["adj_factor"].iloc[1:], DAYS)


@pytest.mark.parametrize("error", ["missing", "duplicate", "wrong exchange", "invalid"])
def test_weekend_must_be_explicit_before_a_monday_open(guard, error):
    data = _inputs(FIRST)
    cal = data["trade_cal"]
    saturday = cal.cal_date.eq("20240106")
    if error == "missing":
        data["trade_cal"] = cal.loc[~saturday]
    elif error == "duplicate":
        data["trade_cal"] = pd.concat([cal, cal.loc[saturday]])
    elif error == "wrong exchange":
        cal.loc[saturday, "exchange"] = "SZSE"
    else:
        cal.loc[saturday, "is_open"] = 2
    with pytest.raises(DataValidationError, match="calendar"):
        _apply(guard, data)
    assert not guard.calls


@pytest.mark.parametrize(
    ("dataset", "field", "value"),
    [
        ("daily", "close", 10.000001),
        ("daily", "pre_close", 10.000001),
        ("daily", "source_ts_code", "000003.SZ"),
        ("adj_factor", "adj_factor", 1.000001),
        ("adj_factor", "source_ts_code", "000003.SZ"),
    ],
)
@pytest.mark.parametrize("date", [THROUGH, FIRST])
def test_same_key_restatement_in_parent_or_prior_open_blocks_append(
    guard, dataset, field, value, date
):
    previous = _manifest(_apply(guard, _inputs(FIRST)))
    data = _inputs(NEXT)
    frame = data[dataset]
    frame.loc[frame.trade_date.eq(date) & frame.ts_code.eq(CODE), field] = value
    before = data["adj_factor"].copy()
    with pytest.raises(DataValidationError, match="restated"):
        _apply(guard, data, NEXT, NEXT, previous)
    pd.testing.assert_frame_equal(before, data["adj_factor"], check_exact=True)
    assert guard.calls == [(THROUGH, FIRST)]


def test_reopening_after_unquoted_session_checks_previous_traded_close(guard):
    previous = _manifest(_apply(guard, _inputs(FIRST)))
    data = _inputs(NEXT)
    f = data["adj_factor"]
    f.loc[f.trade_date.eq(NEXT) & f.ts_code.eq(OTHER), "adj_factor"] = 3.0
    with pytest.raises(DataValidationError, match="broken quote links"):
        _apply(guard, data, NEXT, NEXT, previous)
    assert guard.calls == [(THROUGH, FIRST)]


@pytest.mark.parametrize("change", ["missing", "extra", "changed"])
def test_provider_restatement_rejects_entire_batch_without_mutating_input(
    guard, monkeypatch, change
):
    def provider(settings, dates):
        frame = _remote(dates)
        if change == "missing":
            return frame.iloc[1:]
        if change == "extra":
            return pd.concat([frame, frame.iloc[:1].assign(ts_code="000003.SZ")])
        return frame.assign(adj_factor=1.000001)

    monkeypatch.setattr(adjustment_probe, "probe_adjustments", provider)
    data = _inputs(FIRST)
    before = data["adj_factor"].copy()
    with pytest.raises(DataValidationError, match="provider restatement"):
        _apply(guard, data)
    pd.testing.assert_frame_equal(before, data["adj_factor"], check_exact=True)


def test_readiness_only_accepts_the_bound_release_from_its_effective_date(guard):
    service = guard.service
    folder = service.feature_store.dataset_dir
    manifest = read_manifest(folder)
    assert guard.release.effective == FIRST and AS_OF == LAST
    assert service.check_features(THROUGH).ready
    blocked = service.check_features(AS_OF)
    assert not blocked.ready
    assert any("adjustment verification failed" in e for e in blocked.hard_failures)

    preview = _apply(guard, _inputs(), FIRST, LAST, probe=False)
    assert not guard.calls
    atomic_write_json(manifest_path(folder), {**manifest, **_manifest(preview)})
    assert not service.check_features(AS_OF).ready
    proof = _apply(guard, _inputs(), FIRST, LAST)
    atomic_write_json(manifest_path(folder), {**manifest, **_manifest(proof)})
    assert service.check_features(AS_OF).ready
    assert service.check_features(THROUGH).ready

    altered = dict(proof, version="0" * 64)
    altered.pop("digest")
    for bad in [dict(proof, observed={}), _sealed(altered)]:
        atomic_write_json(manifest_path(folder), {**manifest, **_manifest(bad)})
        assert not service.check_features(AS_OF).ready


def test_release_child_tampering_is_detected_on_new_read(guard):
    proof = _apply(guard, _inputs(), FIRST, LAST)
    processed = guard.service.feature_store.root
    adjustments.verify_feature_release(processed, LAST, _manifest(proof))
    (guard.release.folder / "patch.parquet").write_bytes(b"changed")
    with pytest.raises(DataValidationError, match="changed patch.parquet"):
        adjustments.verify_feature_release(processed, LAST, _manifest(proof))


def test_future_session_cannot_change_previous_observation_hash(guard):
    old = _manifest(_apply(guard, _inputs(FIRST)))
    baseline = _apply(guard, _inputs(NEXT), NEXT, NEXT, previous=old)
    changed = _inputs(NEXT)
    prices = changed["daily"]
    prices.loc[prices.trade_date.eq(NEXT), "close"] = 11.0
    alternative = _apply(guard, changed, NEXT, NEXT, previous=old)
    assert baseline["observed"][FIRST] == alternative["observed"][FIRST]
    assert baseline["observed"][NEXT] != alternative["observed"][NEXT]
    assert _manifest(_apply(guard, _inputs(FIRST))) == old


def test_provider_cannot_switch_original_code_at_the_same_canonical_key(guard, monkeypatch):
    rows = pd.DataFrame(
        {
            "trade_date": [THROUGH],
            "ts_code": ["920680.BJ"],
            "source_ts_code": ["839680.BJ"],
            "adj_factor": [1.0],
        }
    )
    raw = rows[["trade_date", "ts_code", "adj_factor"]].copy()
    monkeypatch.setattr(adjustment_probe, "probe_adjustments", lambda *_: raw)
    with pytest.raises(DataValidationError, match="source_ts_code"):
        adjustments.verify_probe(guard.settings, rows, (THROUGH,))
    raw["ts_code"] = "839680.BJ"
    adjustments.verify_probe(guard.settings, rows, (THROUGH,))


def test_changed_prior_receipt_blocks_next_open_before_calling_provider(guard):
    previous = _manifest(_apply(guard, _inputs(FIRST)))
    previous["feature_adjustment"]["observed"][FIRST] = "f" * 64
    with pytest.raises(DataValidationError, match="FEATURE_ADJUSTMENT"):
        _apply(guard, _inputs(NEXT), NEXT, NEXT, previous=previous)
    assert guard.calls == [(THROUGH, FIRST)]


def test_missing_active_directory_cannot_revert_adjusted_features_to_legacy(guard, tmp_path):
    service = guard.service
    proof = _apply(guard, _inputs(), FIRST, LAST)
    folder = service.feature_store.dataset_dir
    atomic_write_json(manifest_path(folder), {**read_manifest(folder), **_manifest(proof)})
    assert service.check_features(LAST).ready
    (folder.parent / adjustments.ROOT).rename(tmp_path / "offline")
    result = service.check_features(LAST)
    assert not result.ready
    assert any("active release disappeared" in failure for failure in result.hard_failures)


def test_crossing_effective_date_cannot_inject_restated_factors_into_history(guard):
    inputs = _inputs(FIRST)
    before = inputs["adj_factor"].copy()
    with pytest.raises(DataValidationError, match="predates release"):
        _apply(guard, inputs, THROUGH, FIRST)
    pd.testing.assert_frame_equal(inputs["adj_factor"], before, check_exact=True)
    assert not guard.calls
    # An old manifest is a valid predecessor only before release activation.
    proof = _apply(guard, inputs, previous={"requested_end_date": THROUGH})
    assert proof["start"] == FIRST and proof["observed"].keys() == {FIRST}


@pytest.mark.parametrize("damage", ["omitted", "wrong version", "wrong end", "missing observation"])
def test_post_activation_append_requires_prior_release_proof(guard, damage):
    previous = _manifest(_apply(guard, _inputs(FIRST)))
    proof = previous["feature_adjustment"]
    if damage == "omitted":
        previous.pop("feature_adjustment")
    elif damage == "wrong end":
        previous["requested_end_date"] = NEXT
    else:
        if damage == "wrong version":
            proof["version"] = "f" * 64
        else:
            proof["observed"] = {}
        proof.pop("digest")
        previous["feature_adjustment"] = _sealed(proof)
    with pytest.raises(DataValidationError, match="FEATURE_ADJUSTMENT"):
        _apply(guard, _inputs(NEXT), NEXT, NEXT, previous)
    assert guard.calls == [(THROUGH, FIRST)]
