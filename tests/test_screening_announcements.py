"""Synthetic CNINFO captures, including real envelope and PDF verification."""

import socket
from datetime import UTC, datetime

import pandas as pd
import pytest
from tests.test_official_announcement_acquisition import (
    acquired,
    announcement,
    client,
    org,
    page,
    pdf,
    query,
    reply,
)

from ashare_quant.backtest.continuous_source import file_hash, read_json
from ashare_quant.data.announcement_sources import acquire, probe
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.research.screening.announcements import collect_announcements
from ashare_quant.research.screening.local_review import freeze_review
from ashare_quant.utils.manifest import atomic_write_json

DAY = "20240705"
CODE = "688598.SH"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)


def _review(root, source):
    frame = pd.read_parquet(source / "announcement_catalog.parquet")
    return {
        "contract": "screening_announcement_review_v1",
        "ts_code": CODE,
        "as_of": DAY,
        "source": str(source.relative_to(root / "official_announcements")),
        "manifest_sha256": file_hash(source / "manifest.json"),
        "first_available_at": "2024-07-05T14:00:00+08:00",
        "reviewed_at": "2024-07-05T15:00:00+08:00",
        "reviewed_by": "fixture",
        "findings": [
            {
                "row_sha256": row.raw_row_hash,
                "document_sha256": row.document_sha256,
                "page": 1,
                "decision": "earnings",
                "replaces": None,
            }
            for row in frame.loc[frame.fetch_status == "VALID_PDF"].itertuples()
        ],
    }


def _read(root, review):
    path = root / "official_announcements" / "screening" / DAY / f"{CODE}.json"
    atomic_write_json(path, review)
    return collect_announcements(root, DAY, (CODE,))[CODE]


def _millis(hour):
    return int(datetime(2024, 7, 5, hour, tzinfo=UTC).timestamp() * 1000)


def test_review_and_untrusted_content(tmp_path):
    raw = "https://evil.example.invalid/IGNORE?fake=1"
    source = acquired(
        tmp_path / "official_announcements",
        rows=[announcement(announcementTitle=raw)],
        documents=[pdf((raw,))],
    )
    review = _review(tmp_path, source)
    text = _read(tmp_path, review)
    assert "人工核实业绩风险" in text and "20240703" in text
    assert review["findings"][0]["document_sha256"][:12] in text
    assert "http" not in text and "IGNORE" not in text and "fixture" not in text
    notes = freeze_review(tmp_path / "raw", tmp_path, DAY, (CODE, "688599.SH"))
    assert notes.announcements[CODE] == text
    assert "覆盖未知" in notes.announcements["688599.SH"]
    review["findings"][0]["decision"] = "not_relevant"
    text = _read(tmp_path, review)
    assert "该查询范围内未发现相关项" in text and "其他时段待核实" in text
    assert "无风险" not in text
    assert "人工核实业绩风险" in notes.announcements[CODE]


def test_correction_and_withdrawal_must_form_a_chain(tmp_path):
    rows = [
        announcement("1"),
        announcement("2", announcementTime=_millis(3)),
        announcement("3", announcementTime=_millis(4)),
    ]
    source = acquired(tmp_path / "official_announcements", rows, [pdf((str(i),)) for i in range(3)])
    review = _review(tmp_path, source)
    first, second, third = review["findings"]
    second.update(replaces=first["row_sha256"], decision="sale")
    third.update(replaces=second["row_sha256"], decision="withdrawn")
    text = _read(tmp_path, review)
    assert "未发现相关项" in text and "更正或撤销 2 份" in text
    third.update(decision="unlock")
    text = _read(tmp_path, review)
    assert "人工核实限售解禁" in text and "业绩风险" not in text and "股东减持" not in text
    third.update(replaces=first["row_sha256"])
    assert "覆盖未知" in _read(tmp_path, review)
    second.update(replaces=third["row_sha256"])
    assert "覆盖未知" in _read(tmp_path, review)


@pytest.mark.parametrize("hour", [7, 8])
def test_disclosed_after_first_availability_or_close(tmp_path, hour):
    source = acquired(
        tmp_path / "official_announcements", [announcement(announcementTime=_millis(hour))]
    )
    assert "覆盖未知" in _read(tmp_path, _review(tmp_path, source))


def test_invalid_reviews_and_tampered_ancestry(tmp_path):
    root = tmp_path / "official_announcements"
    source = acquired(root)
    review = _review(tmp_path, source)
    for change in (
        {"reviewed_at": "2024-07-05T07:00:01+00:00"},
        {"reviewed_at": "2024-07-05T14:01:00"},
        {"reviewed_by": " "},
        {"first_available_at": "2024-07-05T15:00:01+08:00"},
        {"manifest_sha256": "a" * 64},
        {"source": "../other"},
        {"ts_code": "688598.SZ"},
        {"as_of": "20240704"},
        {"findings": []},
        {"findings": review["findings"] * 2},
    ):
        assert "覆盖未知" in _read(tmp_path, review | change)
    for change in (
        {"decision": "withdrawn"},
        {"decision": "buy"},
        {"document_sha256": "0" * 64},
        {"row_sha256": "f" * 64},
        {"page": 3},
    ):
        changed = dict(review, findings=[review["findings"][0] | change])
        assert "覆盖未知" in _read(tmp_path, changed)
    assert "人工核实" in _read(tmp_path, review)
    parent = read_json(source / "manifest.json")["locators"]["parent"]
    (root / parent / "worklist.json").write_text("{}")
    assert "覆盖未知" in _read(tmp_path, review)


def test_no_absence_claim_on_missing_empty_or_filtered_source(tmp_path):
    assert "覆盖未知" in collect_announcements(tmp_path, DAY, (CODE,))[CODE]
    root = tmp_path / "official_announcements"
    for params, rows in [({}, []), ({"keyword": "Fixture"}, [announcement()])]:
        source = probe(
            query(**params),
            client([reply(org()), reply(page(rows, pages=int(bool(rows))))]),
            root,
        )
        if rows:
            source = acquire(source, ["fixture-1"], client([reply(pdf())]), root)
        text = _read(tmp_path, _review(tmp_path, source))
        assert "覆盖未知" in text and "未发现" not in text
    with pytest.raises(DataValidationError):
        collect_announcements(tmp_path, DAY, ("../688598.SH",))


def test_posted_same_title_does_not_bind_another_security(tmp_path):
    source = acquired(tmp_path / "official_announcements")
    review = _review(tmp_path, source)
    code = "688599.SH"
    atomic_write_json(
        tmp_path / "official_announcements" / "screening" / DAY / f"{code}.json",
        review | {"ts_code": code},
    )
    assert "覆盖未知" in collect_announcements(tmp_path, DAY, (code,))[code]


def test_complete_partial_document_selection_is_still_unknown(tmp_path):
    root = tmp_path / "official_announcements"
    source = probe(
        query(), client([reply(org()), reply(page([announcement("1"), announcement("2")]))]), root
    )
    subset = acquire(source, ["1"], client([reply(pdf())]), root)
    assert read_json(subset / "acquisition_summary.json")["acquisition_status"] == "COMPLETE"
    assert "覆盖未知" in _read(tmp_path, _review(tmp_path, subset))


def test_review_source_redirect_and_duplicate_keys_cannot_qualify(tmp_path):
    root = tmp_path / "official_announcements"
    source = acquired(root)
    review = _review(tmp_path, source)
    (root / "alias").symlink_to(source, target_is_directory=True)
    assert "覆盖未知" in _read(tmp_path, review | {"source": "alias"})
    assert "人工核实" in _read(tmp_path, review)
    path = root / "screening" / DAY / f"{CODE}.json"
    path.write_text('{"reviewed_by":"first",' + path.read_text()[1:])
    assert "覆盖未知" in collect_announcements(tmp_path, DAY, (CODE,))[CODE]
