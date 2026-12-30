"""Exercise sparse event ingestion, raw versions and all-market option refresh."""

import json
import shutil
from io import BytesIO

import pandas as pd
import pytest
import requests
from pydantic import SecretStr

from ashare_quant import cli
from ashare_quant.config import load_settings
from ashare_quant.data import paged_observations as paged
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError, TusharePermissionError
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.validation import DataValidator

DAY = "20261226"  # Saturday: sparse publications do not follow trading sessions.
EVENTS = ("pledge_stat", "pledge_detail", "repurchase", "stk_holdertrade")
EXCHANGES = ("SSE", "SZSE", "CFFEX", "DCE", "CZCE", "SHFE", "INE", "GFEX")


def row(name, amount=1, day=DAY):
    result = {"ts_code": "000001.SZ", "amount": amount}
    result["end_date" if name == "pledge_stat" else "ann_date"] = day
    if name in {"pledge_detail", "stk_holdertrade"}:
        result["holder_name"] = "holder"
    if name == "stk_holdertrade":
        result["in_de"] = "IN"
    return result


class Pages:
    def __init__(self):
        self.calls = []
        self.amounts = [1, 2, 3, 4]
        self.change = None

    def query(self, endpoint, **params):
        self.calls.append((endpoint, params.copy()))
        day = params.get("ann_date", params.get("end_date", DAY))
        if endpoint == "opt_basic":
            exchange = params.get("exchange", "UNKNOWN")
            rows = [
                {"ts_code": f"{i}.{exchange}", "name": f"C{i}", "exchange": exchange}
                for i in self.amounts
            ]
            fields = ["ts_code", "name", "exchange"]
        else:
            rows = [row(endpoint, i, day) for i in self.amounts]
            fields = list(row(endpoint))
        start = params.get("offset", 0)
        frame = pd.DataFrame(rows[start : start + params.get("limit", 2)], columns=fields)
        return self.change(frame, params) if self.change else frame


@pytest.fixture
def env(tmp_path):
    settings = load_settings("config/default.yaml")
    settings.data.tushare_page_size = 2
    settings.paths.runs = tmp_path / "runs"
    settings.paths.data_quality_logs = tmp_path / "quality"
    store = ParquetDataStore(tmp_path / "raw")
    pages = Pages()
    return DataIngestionService(settings, store, client=pages), store, pages


@pytest.mark.parametrize("name", EVENTS)
def test_exact_day_pages_versions_and_repeat(env, name):
    service, store, pages = env
    spec = get_dataset_spec(name)
    service.init((name,), DAY, DAY)
    assert pages.calls == [
        (name, {spec.date_column: DAY, "limit": 2, "offset": n}) for n in (0, 2, 4)
    ]
    view = store.read_dataset(spec)
    assert sorted(view.amount) == [1, 2, 3, 4]
    assert view.source_version.nunique() == 1
    assert view.observation_hash.nunique() == 4
    assert set(view.identity_status) == {"AMBIGUOUS"}
    first = view.observed_at_utc.tolist()
    pages.amounts = [3, 4, 1, 2]
    service.init((name,), DAY, DAY)
    assert store.read_dataset(spec).observed_at_utc.tolist() == first
    pages.amounts = [5, 5]
    service.update((name,), DAY)
    updated = store.read_dataset(spec)
    assert sorted(updated.amount) == [1, 2, 3, 4, 5, 5]
    assert updated.source_version.nunique() == 2
    assert sorted(json.loads(v)["amount"] for v in updated.raw_row_json) == [1, 2, 3, 4, 5, 5]
    result = DataValidator(store).validate_dataset(spec)
    assert result.ok and any("AMBIGUOUS" in w for w in result.warnings)


@pytest.mark.parametrize(
    "problem",
    ["ignored_offset", "overlap", "bad_date", "schema", "short_more", "columnless", "oversize"],
)
def test_partial_slice_never_published(env, problem):
    service, store, pages = env

    def change(frame, params):
        if params["offset"] == 2:
            if problem == "ignored_offset":
                return pd.DataFrame([row("repurchase", 1), row("repurchase", 2)])
            if problem == "overlap":
                return pd.DataFrame([row("repurchase", 2), row("repurchase", 3)])
            if problem == "bad_date":
                return frame.assign(ann_date="20261225")
            if problem == "schema":
                return frame.assign(other=0)
            if problem == "short_more":
                frame = frame.head(1)
                frame.attrs["has_more"] = True
            if problem == "columnless":
                return pd.DataFrame()
            if problem == "oversize":
                return pd.concat([frame, frame])
        return frame

    pages.change = change
    with pytest.raises(DataValidationError):
        service.init(("repurchase",), DAY, DAY)
    assert not store.status(get_dataset_spec("repurchase")).exists


def test_verified_empty_is_not_a_row_or_a_missing_request(env):
    service, store, pages = env
    pages.amounts = []
    service.init(("pledge_stat",), DAY, DAY)
    assert store.read_dataset(get_dataset_spec("pledge_stat")).empty
    (report,) = service.scan_gaps(("pledge_stat",), DAY, "20261227")
    assert not report.skipped and report.missing_dates == ("20261227",)
    pages.amounts = [1]
    service.update(("pledge_stat",), "20261227")
    assert not service.scan_gaps(("pledge_stat",), DAY, "20261227")[0].has_gaps


def test_no_implicit_backfill_and_cross_month_seed_floor(env):
    service, store, pages = env
    name = "pledge_stat"
    with pytest.raises(DataValidationError, match="explicit"):
        service.init((name,), end_date=DAY)
    assert service.update((name,), end_date=DAY)[0].skipped and not pages.calls
    pages.amounts = []
    service.init((name,), "20261130", "20261201")
    pages.calls.clear()
    service.update((name,), "20261202")
    assert [p["end_date"] for _, p in pages.calls] == ["20261130", "20261201", "20261202"]
    assert store.status(get_dataset_spec(name)).max_date is None
    pages.calls.clear()
    with pytest.raises(DataValidationError, match="stale"):
        service.update((name,), "20270201")
    assert not pages.calls


@pytest.mark.parametrize(
    "name,limit",
    [
        ("pledge_stat", 1000),
        ("pledge_detail", 1000),
        ("repurchase", 2000),
        ("stk_holdertrade", 3000),
        ("opt_basic", 1000),
    ],
)
def test_default_page_size_is_capped(env, name, limit):
    service, _, pages = env
    service._settings.data.tushare_page_size = 6000
    service.init((name,), DAY, DAY)
    assert {p["limit"] for _, p in pages.calls} == {limit}


def test_option_exchanges_fail_closed_and_preserve_archive(env):
    service, store, pages = env
    spec = get_dataset_spec("opt_basic")
    service.init((spec.name,), DAY, DAY)
    assert len(store.read_dataset(spec)) == 32
    for ex in EXCHANGES:
        assert [p["offset"] for _, p in pages.calls if p["exchange"] == ex] == [0, 2, 4]
    path = store.dataset_dir(spec) / "snapshot=latest/data.parquet"
    before = path.read_bytes()
    for amounts in ([], [1, 2, 3], [1, 1, 3, 4]):
        pages.amounts = amounts
        with pytest.raises(DataValidationError):
            service.update((spec.name,), DAY, refresh_snapshots=True)
        assert path.read_bytes() == before
    pages.amounts = [1, 2, 3, 4, 5]
    service.update((spec.name,), DAY, refresh_snapshots=True)
    assert len(store.read_dataset(spec)) == 40
    assert any(p.read_bytes() == before for p in store.root.rglob("*.parquet") if p != path)
    assert DataValidator(store).validate_dataset(spec).ok


def test_permission_after_first_page_does_not_publish(env):
    service, store, pages = env

    def deny(frame, p):
        if p["offset"]:
            raise TusharePermissionError("permission denied")
        return frame

    pages.change = deny
    results = service.init(("pledge_detail",), DAY, DAY)
    assert results[0].refresh_failed
    assert not DataValidator(store).validate_all(("pledge_detail",), downloads=results)[0].ok
    assert not store.status(get_dataset_spec("pledge_detail")).exists


def test_legacy_partition_archived_not_a_paging_receipt(env):
    service, store, pages = env
    spec = get_dataset_spec("pledge_detail")
    path = store.dataset_dir(spec) / "year=2026/month=12/data.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame([row(spec.name, 99)]).to_parquet(path, index=False)
    before = path.read_bytes()
    assert service.scan_gaps((spec.name,), DAY, DAY)[0].missing_dates == (DAY,)
    assert store.read_dataset(spec).legacy_provenance.all()
    assert path.read_bytes() == before
    pages.amounts = [1, 2]
    service.update((spec.name,), DAY)
    after = store.read_dataset(spec)
    assert after.amount.tolist() == [99, 1, 2]
    assert after.legacy_provenance.tolist() == [True, False, False]
    assert not service.scan_gaps((spec.name,), DAY, DAY)[0].has_gaps
    (archive,) = (store.root / ".observation-history" / spec.name).glob("*.parquet")
    assert archive.read_bytes() == before
    assert store.status(spec).rows == 3


@pytest.mark.parametrize("damage", ["amount", "terminal", "offset", "flags", "empty_receipt"])
def test_rebuild_after_tampering(env, damage):
    service, store, pages = env
    spec = get_dataset_spec("repurchase")
    service.init((spec.name,), DAY, DAY)
    pages.amounts = []
    service.init((spec.name,), "20261227", "20261227")
    path = store.dataset_dir(spec) / "year=2026/month=12/data.parquet"
    frame = pd.read_parquet(path)
    receipts = frame.attrs[paged.CONTRACT]
    chain = receipts[frame.source_version.iloc[0]]["pages"]
    if damage == "amount":
        frame.loc[0, "amount"] = 100
    elif damage == "flags":
        frame.loc[0, "identity_status"] = "SINGLE_OBSERVATION"
    elif damage == "empty_receipt":
        del receipts[next(k for k, r in receipts.items() if not r["rows"])]
    else:
        if damage == "offset":
            chain[1]["params"]["offset"] = 0
        else:
            chain.pop()
        # Even a consistent inventory checksum must not bypass reconstruction.
        frame.attrs[paged.CONTRACT + "_sha256"] = paged._digest(receipts)
    frame.to_parquet(path, index=False)
    before = path.read_bytes()
    assert not DataValidator(store).validate_dataset(spec).ok
    with pytest.raises(DataValidationError):
        service.update((spec.name,), DAY)
    assert path.read_bytes() == before


def test_request_budget_and_monthly_commit(env, monkeypatch):
    service, store, pages = env
    spec = get_dataset_spec("stk_holdertrade")
    monkeypatch.setattr(paged, "MAX_OFFSET", 2)
    pages.change = lambda frame, p: frame.head(1) if p["ann_date"] == "20261130" else frame
    with pytest.raises(DataValidationError, match="budget"):
        service.init((spec.name,), "20261130", "20261201")
    assert [(p["ann_date"], p["offset"]) for _, p in pages.calls] == [
        ("20261130", 0),
        ("20261201", 0),
        ("20261201", 2),
    ]
    assert service.scan_gaps((spec.name,), "20261130", "20261201")[0].missing_dates == ("20261201",)
    assert store.status(spec).rows == 1


def test_option_wrong_last_exchange_does_not_replace(env):
    service, store, pages = env
    spec = get_dataset_spec("opt_basic")
    service.init((spec.name,), DAY, DAY)
    before = store.read_dataset(spec)
    pages.change = lambda f, p: f.assign(exchange="SSE") if p["exchange"] == "GFEX" else f
    with pytest.raises(DataValidationError, match="scope"):
        service.update((spec.name,), DAY, refresh_snapshots=True)
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)


@pytest.mark.parametrize("name", ["opt_basic", "pledge_stat"])
def test_duplicate_physical_partition_is_not_a_second_source(env, name):
    service, store, _ = env
    spec = get_dataset_spec(name)
    service.init((name,), DAY, DAY)
    root = store.dataset_dir(spec)
    (path,) = root.rglob("*.parquet")
    duplicate = root / "stray" / path.relative_to(root)
    duplicate.parent.mkdir(parents=True)
    shutil.copyfile(path, duplicate)
    assert not DataValidator(store).validate_dataset(spec).ok
    with pytest.raises(DataValidationError):
        store.read_dataset(spec)
    with pytest.raises(DataValidationError):
        service.update((name,), DAY, refresh_snapshots=True)


def test_offline_cli_receipts_and_validation(env, monkeypatch):
    service, store, pages = env
    settings = service._settings
    settings.tushare_token = SecretStr("fixture")
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr("ashare_quant.data.tushare_client.ts.pro_api", lambda *_: pytest.fail())

    def send(adapter, request, **kwargs):
        assert request.url == "https://api.tushare.pro/" and kwargs["verify"]
        body = json.loads(request.body)
        frame = pages.query(body["api_name"], **body["params"])
        items = frame.values.tolist()
        if body["params"]["offset"] == 0:
            items[0][frame.columns.get_loc("amount")] = 2**53 + 1
            items[1][frame.columns.get_loc("amount")] = None
        payload = {"code": 0, "data": {"fields": list(frame), "items": items}}
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(json.dumps(payload).encode())
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    cmd = ["data", "--storage-root", str(store.root)]
    target = ["--dataset", "pledge_stat"]
    window = [*target, "--start-date", DAY, "--end-date", DAY]
    assert cli.main([*cmd, "init", *window]) == 0
    assert len(pages.calls) == 3
    assert cli.main([*cmd, "validate", *target]) == 0
    assert cli.main([*cmd, "gaps", *window]) == 0
    assert cli.main([*cmd, "gaps", *window[:-1], "20261227"]) == 1
    assert len(pages.calls) == 3
    (path,) = store.root.rglob("*.parquet")
    frame = pd.read_parquet(path)
    assert [json.loads(r)["amount"] for r in frame.raw_row_json] == [2**53 + 1, None, 3, 4]
    frame.loc[0, "observation_hash"] = "0" * 64
    frame.to_parquet(path, index=False)
    assert cli.main([*cmd, "validate", *target]) == 1


def test_option_exchanges_cannot_be_reassigned(env):
    service, store, pages = env
    spec = get_dataset_spec("opt_basic")
    service.init((spec.name,), DAY, DAY)
    before = store.read_dataset(spec)

    def swap(f, p):
        replacement = {"SSE": "SZSE", "SZSE": "SSE"}.get(p["exchange"])
        if replacement:
            return f.assign(ts_code=f.ts_code.str.replace(p["exchange"], replacement, regex=False))
        return f

    pages.change = swap
    with pytest.raises(DataValidationError, match="exchange"):
        service.update((spec.name,), DAY, refresh_snapshots=True)
    pd.testing.assert_frame_equal(store.read_dataset(spec), before)
