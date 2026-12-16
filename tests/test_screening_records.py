"""No outcomes, credentials or production state participate in list registration."""

import json
from datetime import datetime, timedelta

import pytest
from tests.test_screening_api import NOW
from tests.test_screening_service import SOURCE, scenario

from ashare_quant.config.settings import ScreeningSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.orchestration.lock import ProductionLockError, production_lock
from ashare_quant.research.screening import records, service
from ashare_quant.research.screening.api import Client
from ashare_quant.utils.manifest import atomic_write_json

DAY = SOURCE[0]
LATER = NOW + timedelta(days=30)


def _published(tmp_path):
    settings, batch, client, calls = scenario(tmp_path)
    service.probe(settings, client=client)
    report = service.execute(settings, *SOURCE, client=client)
    return settings, batch, client, report, calls


def test_first_ready_replayed_after_display_expiry(tmp_path):
    settings, batch, client, report, calls = _published(tmp_path)
    path = settings.paths.runs / "ai_screening" / "daily" / DAY / "first.json"
    original = path.read_bytes()
    assert service.load_report(settings, *SOURCE, report["screen_id"], now=LATER)["status"] == (
        "EXPIRED"
    )
    row, source = records.read_day(settings, DAY, LATER)
    assert source == batch and row["status"] == "READY"
    assert len(row["pool"]) == 50
    assert row["baseline"] == row["pool"][:5]
    assert row["selected"] == row["pool"][:4] + [row["pool"][36]]
    assert row["intersection"] == row["pool"][:4]
    assert row["added"] == [row["pool"][36]] and row["removed"] == [row["pool"][4]]
    assert row["outcomes"] == {}
    assert row["micro_usd"] == report["micro_usd"]
    assert row["report_hash"] == canonical_payload_hash(report)
    assert row["batch_hash"] == batch.digest
    assert records.read_day(settings, DAY, NOW - timedelta(seconds=1))[0]["status"] == (
        "SOURCE_UNAVAILABLE"
    )
    records.record_failure(settings, DAY, "UNKNOWN")
    records.record_report(settings, report, now=LATER)
    assert path.read_bytes() == original
    assert not (path.parent / "failure.json").exists()
    assert calls == ["screen_probe", "pool_review", "select_five"]


def test_another_valid_publication_never_displaces_first(tmp_path):
    settings, _, client, report, _ = _published(tmp_path)
    original = settings.research.screening
    settings.research.screening = ScreeningSettings(mode="manual", second_output_tokens=5000)
    next_client = Client(
        settings, tmp_path, sender=client.sender, now=lambda: NOW + timedelta(minutes=1)
    )
    later = service.execute(settings, *SOURCE, client=next_client)
    assert later["status"] == "READY" and later["screen_id"] != report["screen_id"]
    # The new protocol cannot replay the first release. Never seek a compatible replacement.
    assert records.read_day(settings, DAY, LATER)[0]["status"] == "SOURCE_UNAVAILABLE"
    settings.research.screening = original
    row, _ = records.read_day(settings, DAY, LATER)
    assert row["screen_id"] == report["screen_id"]


def test_failure_then_insufficient_then_first_valid(tmp_path):
    settings, batch, client, _ = scenario(tmp_path)
    assert records.read_day(settings, DAY, NOW)[0]["status"] == "MISSING"
    assert not (settings.paths.runs / "ai_screening").exists()
    records.record_failure(settings, DAY, "REFUSED")
    assert records.read_day(settings, DAY, NOW)[0]["status"] == "REFUSED"
    service.probe(settings, client=client)
    send = client.sender

    def insufficient(*args):
        reply = send(*args)
        for item in reply.data["reviews"][4:]:
            item.update(disposition="exclude", reason_codes=["risk"])
        return reply

    client.sender = insufficient
    service.execute(settings, *SOURCE, client=client)
    row, source = records.read_day(settings, DAY, LATER)
    assert source == batch and row["status"] == "INSUFFICIENT"
    assert row["selected"] == row["removed"] == [] and len(row["pool"]) == 50
    settings.research.screening = ScreeningSettings(mode="manual", second_output_tokens=5000)
    next_client = Client(settings, tmp_path, sender=send, now=lambda: NOW + timedelta(minutes=5))
    report = service.execute(settings, *SOURCE, client=next_client)
    row, _ = records.read_day(settings, DAY, LATER)
    assert row["screen_id"] == report["screen_id"] and row["status"] == "READY"


def test_late_registration_cannot_backdate_a_completed_report(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        # Simulate an interruption between the report commit and daily registration.
        patch.setattr(records, "record_report", lambda *args, **kwargs: None)
        settings, batch, client, report, calls = _published(tmp_path)
    assert service.execute(settings, *SOURCE, client=client) == report
    assert records.read_day(settings, DAY, LATER)[0]["status"] == "MISSING"
    expiry = datetime.fromisoformat(batch.expires_at)
    records.record_report(settings, report, now=expiry)
    row, _ = records.read_day(settings, DAY, LATER)
    assert row["status"] == "EXPIRED" and not row["selected"] and not row["removed"]
    assert row["micro_usd"] == report["micro_usd"]
    assert calls == ["screen_probe", "pool_review", "select_five"]


@pytest.mark.parametrize("edit", ["list", "cost", "source", "redirect"])
def test_changed_record_or_publication_never_falls_back(tmp_path, edit):
    settings, _, _, _, _ = _published(tmp_path)
    path = settings.paths.runs / "ai_screening" / "daily" / DAY / "first.json"
    if edit == "source":
        (settings.paths.reports / DAY / "decision.json").write_text("{}")
    elif edit == "redirect":
        moved = path.rename(tmp_path / "redirect.json")
        path.symlink_to(moved)
    else:
        data = json.loads(path.read_text())
        if edit == "list":
            data["row"]["selected"] = data["row"]["baseline"]
        else:
            data["row"]["micro_usd"] = 0
        data["digest"] = canonical_payload_hash(data["row"])
        atomic_write_json(path, data)
    row, source = records.read_day(settings, DAY, LATER)
    assert source is None and row["status"] == "SOURCE_UNAVAILABLE"
    assert row["selected"] == [] and row["outcomes"] == {} and row["micro_usd"] is None


def test_lock_and_untrusted_failure_code_are_isolated(tmp_path):
    settings, _, _, _ = scenario(tmp_path, 0)
    path = settings.paths.runs / "ai_screening" / "daily" / DAY
    with production_lock(path / "claim.lock", command="other"):
        with pytest.raises(ProductionLockError):
            records.record_failure(settings, DAY, "REFUSED")
    assert records.read_day(settings, DAY, NOW)[0]["status"] == "MISSING"
    records.record_failure(settings, DAY, "raw error should never be stored")
    assert records.read_day(settings, DAY, NOW)[0]["status"] == "FAILED"
    assert "raw error" not in (path / "failure.json").read_text()
    with pytest.raises(DataValidationError):
        records.record_failure(settings, "../unsafe", "READY")


@pytest.mark.parametrize("status", ["PILOT_REQUIRED", "WORKER_FAILED", "LOCKED", "REFUSED"])
def test_failed_usage_is_optional_checked_and_replayed(tmp_path, status):
    settings, _, _, _ = scenario(tmp_path, 0)
    with pytest.raises(DataValidationError):
        records.record_failure(settings, DAY, status, micro_usd=-1)
    records.record_failure(settings, DAY, status, micro_usd=124)
    row, batch = records.read_day(settings, DAY, NOW)
    assert batch is None and row["status"] == status and row["micro_usd"] == 124
    path = settings.paths.runs / "ai_screening" / "daily" / DAY / "failure.json"
    data = json.loads(path.read_text())
    data["row"]["micro_usd"] = True
    data["digest"] = canonical_payload_hash(data["row"])
    atomic_write_json(path, data)
    assert records.read_day(settings, DAY, NOW)[0]["status"] == "SOURCE_UNAVAILABLE"
