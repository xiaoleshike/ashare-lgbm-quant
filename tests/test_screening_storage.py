"""Load the final screening artifact through the same replay used before publication."""

import json
from datetime import datetime, timedelta

import pytest
from tests.screening_replies import fake_first, fake_second
from tests.test_screening_api import NOW, fake_reply
from tests.test_screening_evidence import fixture_settings

from ashare_quant.config.settings import ScreeningSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.research.screening import storage
from ashare_quant.research.screening.api import Receipt, request_body, screen_id
from ashare_quant.research.screening.budget import charge
from ashare_quant.research.screening.evidence import build_evidence
from ashare_quant.research.screening.storage import publish, read_report
from ashare_quant.utils.manifest import atomic_write_json

OPTIONS = ScreeningSettings(mode="manual")


def _receipt(body, data):
    reply = fake_reply(body, data)
    return Receipt(
        request_id=reply.response_id.removeprefix("resp_"),
        request_hash=canonical_payload_hash(body),
        reply=reply,
        micro_usd=charge(reply),
        elapsed_ms=20,
    )


def _case(tmp_path, n=5, insufficient=False):
    settings = fixture_settings(tmp_path, n)
    batch = build_evidence(settings, "20240102", "fixture_run")
    root = settings.paths.reports
    target = root / "ai_screening" / batch.as_of / screen_id(OPTIONS, batch)
    receipts = []
    if n >= 5:
        first = fake_first(batch)
        if insufficient:
            for row in first["reviews"][4:]:
                row.update(disposition="exclude", reason_codes=["risk"])
        receipts.append(_receipt(request_body(OPTIONS, batch), first))
        if not insufficient:
            receipts.append(_receipt(request_body(OPTIONS, batch, first), fake_second(batch)))
    return root, batch, target, receipts


@pytest.mark.parametrize(
    ("size", "short", "steps", "expected"),
    [
        (0, False, 0, "INSUFFICIENT"),
        (4, False, 0, "INSUFFICIENT"),
        (5, True, 1, "INSUFFICIENT"),
        (5, False, 2, "READY"),
        (50, False, 2, "READY"),
    ],
)
def test_load_real_round_contract(tmp_path, size, short, steps, expected):
    root, batch, target, receipts = _case(tmp_path, size, short)
    report = publish(root, OPTIONS, batch, receipts, NOW)
    assert read_report(root, ScreeningSettings(), batch, target.name, NOW) == report
    assert report["status"] == expected
    assert len(report["reviews"]) == (size if steps else 0)
    assert len(report["picks"]) == (5 if steps == 2 else 0)
    assert report["micro_usd"] == sum(r.micro_usd for r in receipts)
    assert report["batch"] == batch.model_dump(mode="json")
    assert json.loads((target / "top5.json").read_text()) == report
    assert expected in (target / "top5.md").read_text()
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["output_hashes"] == {
        p.name: file_sha256(p) for p in target.iterdir() if p.name != "manifest.json"
    }
    assert len(manifest["rounds"]) == steps
    if steps == 2:
        a, b = manifest["rounds"]
        assert a["response_hash"] == b["previous_response_hash"]
        for i in (1, 2):
            body = (target / f"round_{i}_request.json").read_text()
            assert ".SZ" not in body and batch.run_id not in body
    if size == 50:
        assert "000037.SZ" in (target / "top5.md").read_text()
    with pytest.raises(DataValidationError, match="SCREEN_ALREADY_PUBLISHED"):
        publish(root, OPTIONS, batch, receipts, NOW + timedelta(seconds=1))
    assert read_report(root, OPTIONS, batch, target.name, NOW) == report


def test_observation_expiry_does_not_rewrite_history(tmp_path):
    root, batch, target, receipts = _case(tmp_path)
    report = publish(root, OPTIONS, batch, receipts, NOW)
    deadline = datetime.fromisoformat(batch.expires_at)
    assert read_report(root, OPTIONS, batch, target.name, deadline - timedelta(seconds=1)) == report
    expired = read_report(root, OPTIONS, batch, target.name, deadline)
    assert expired == {**report, "status": "EXPIRED"}
    assert json.loads((target / "top5.json").read_text()) == report
    assert report["status"] == "READY"
    with pytest.raises(DataValidationError):
        read_report(root, OPTIONS, batch, target.name, NOW - timedelta(seconds=1))


def test_already_expired_when_published(tmp_path):
    root, batch, target, receipts = _case(tmp_path)
    deadline = datetime.fromisoformat(batch.expires_at)
    report = publish(root, OPTIONS, batch, receipts, deadline)
    assert report["status"] == "EXPIRED"
    assert report == read_report(root, OPTIONS, batch, target.name, deadline)
    assert "EXPIRED" in (target / "top5.md").read_text()


def test_invalid_rounds_time_or_usage_never_publish(tmp_path):
    root, batch, target, receipts = _case(tmp_path)
    a, b = receipts
    for invalid in (
        [],
        [a],
        [b],
        [b, a],
        [a, b, a],
        [a, b.model_copy(update={"micro_usd": 0})],
        [a, b.model_copy(update={"request_id": a.request_id})],
    ):
        with pytest.raises(DataValidationError):
            publish(root, OPTIONS, batch, invalid, NOW)
    for invalid_time in (
        NOW.replace(tzinfo=None),
        datetime.fromisoformat(batch.published_at) - timedelta(seconds=1),
    ):
        with pytest.raises(DataValidationError):
            publish(root, OPTIONS, batch, receipts, invalid_time)
    assert not target.exists()


def test_mixing_two_valid_first_rounds_changes_second_request(tmp_path):
    root, batch, target, receipts = _case(tmp_path)
    first = fake_first(batch)
    first["reviews"].reverse()
    other = _receipt(request_body(OPTIONS, batch), first)
    with pytest.raises(DataValidationError):
        publish(root, OPTIONS, batch, [other, receipts[1]], NOW)
    assert not target.exists()


@pytest.mark.parametrize(
    ("name", "mutate"),
    [
        ("top5.json", lambda d: d.update(micro_usd=1)),
        ("reviews.json", lambda d: d["reviews"].pop()),
        ("batch.json", lambda d: d.update(run_id="other")),
        ("round_1_request.json", lambda d: d.update(store=True)),
        ("round_2_request.json", lambda d: d.update(input="other")),
        ("round_1_response.json", lambda d: d["receipt"].update(micro_usd=0)),
        ("round_2_response.json", lambda d: d.update(previous_response_hash="0" * 64)),
        (
            "round_2_response.json",
            lambda d: d["receipt"]["reply"]["data"]["picks"][0].update(ai_rank=5),
        ),
        ("top5.md", None),
    ],
)
def test_reject_change_even_with_recomputed_child_hash(tmp_path, name, mutate):
    root, batch, target, receipts = _case(tmp_path)
    publish(root, OPTIONS, batch, receipts, NOW)
    path = target / name
    if mutate is None:
        path.write_text("unverified content")
    else:
        value = json.loads(path.read_text())
        mutate(value)
        atomic_write_json(path, value)
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["output_hashes"][name] = file_sha256(path)
    atomic_write_json(target / "manifest.json", manifest)
    with pytest.raises(DataValidationError):
        read_report(root, OPTIONS, batch, target.name, NOW)


def test_no_path_discovery_or_redirected_reads(tmp_path):
    root, batch, target, receipts = _case(tmp_path)
    publish(root, OPTIONS, batch, receipts, NOW)
    with pytest.raises(DataValidationError):
        read_report(root, OPTIONS, batch, "../" + target.name, NOW)
    with pytest.raises(DataValidationError):
        read_report(root, OPTIONS, batch.model_copy(update={"run_id": "other"}), target.name, NOW)
    path = target / "round_1_response.json"
    saved = path.rename(tmp_path / "saved.json")
    with pytest.raises(DataValidationError):
        read_report(root, OPTIONS, batch, target.name, NOW)
    path.symlink_to(saved)
    with pytest.raises(DataValidationError):
        read_report(root, OPTIONS, batch, target.name, NOW)


def test_stage_readback_after_manifest_before_rename(tmp_path, monkeypatch):
    root, batch, target, receipts = _case(tmp_path)
    writes = []

    def injected(path, value):
        writes.append(path.name)
        atomic_write_json(path, value)
        if path.name == "manifest.json":
            assert not target.exists()
            (path.parent / "top5.md").write_text("damaged during staging")

    monkeypatch.setattr(storage, "atomic_write_json", injected)
    with pytest.raises(DataValidationError):
        publish(root, OPTIONS, batch, receipts, NOW)
    assert writes[-1] == "manifest.json" and list(target.parent.iterdir()) == []
