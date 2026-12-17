"""Incidents attest file conflicts; they do not change the publication gate."""

import json
from pathlib import Path

import pytest
from tests.test_publication_protection import DAY, published

from ashare_quant.cli import main
from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import file_sha256
from ashare_quant.orchestration.lock import ProductionLockError, production_lock
from ashare_quant.orchestration.publication import guard_publication
from ashare_quant.orchestration.publication_incidents import register_incident, validate_incident
from ashare_quant.utils.manifest import atomic_write_json


def setup(root):
    run = published(root)
    settings = AppSettings.model_validate(
        {
            "paths": {
                "runs": root / "runs",
                "reports": root / "reports",
                "paper_trading": root / "paper",
            }
        }
    )
    day = root / "reports" / DAY
    pin = file_sha256(day / "closed_loop" / run.run_id / "manifest.json")
    return settings, day, dict(as_of=DAY, run_id=run.run_id, receipt_sha256=pin)


def test_register_exact_evidence_is_idempotent_and_never_authorizes(tmp_path):
    settings, day, args = setup(tmp_path)
    with pytest.raises(DataValidationError, match="NO_CONFLICT"):
        register_incident(settings, **args)
    target = day / "ranking.csv"
    target.write_bytes(b"altered")
    run_id = "second_run"
    path = tmp_path / "runs" / "20240501" / run_id / "manifest.json"
    atomic_write_json(
        path,
        dict(
            status="failed",
            run_id=run_id,
            production_run_id=run_id,
            pipeline_type="production_daily",
            as_of=DAY,
            stages=[
                dict(
                    name="model_predict", status="success", result={"artifact_paths": [str(target)]}
                ),
                dict(name="paper_trading_daily", status="failed"),
            ],
        ),
    )
    before = {p: file_sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    output = register_incident(settings, **args)
    incident = validate_incident(settings, output)
    assert incident["conflicting_run_ids"] == [run_id]
    assert incident["affected_components"] == ["model_predict"]
    assert "paper_trading_daily" in incident["verified_intact_components"]
    assert not incident["execution_authorized"] and not incident["recovery_authorized"]
    assert register_incident(settings, **args) == output
    assert all(file_sha256(p) == sha for p, sha in before.items())
    with pytest.raises(DataValidationError, match="INTEGRITY_CONFLICT"):
        guard_publication(settings.paths.reports, settings.paths.runs, DAY, allow_skip=True)
    original = file_sha256(output / "manifest.json")
    target.write_bytes(b"changed again")
    with pytest.raises(DataValidationError):
        validate_incident(settings, output)
    assert register_incident(settings, **args) != output
    assert file_sha256(output / "manifest.json") == original


@pytest.mark.parametrize("change", ["run_id", "receipt_sha256", "as_of"])
def test_wrong_anchor_does_not_publish(tmp_path, change):
    settings, day, args = setup(tmp_path)
    (day / "ranking.csv").write_bytes(b"changed")
    args[change] = {"run_id": "../wrong", "as_of": "20240106", "receipt_sha256": "1" * 64}[change]
    with pytest.raises(DataValidationError):
        register_incident(settings, **args)
    assert not (settings.paths.reports / "production_publication_incidents").exists()


def test_rehashed_child_does_not_bypass_business_reconstruction(tmp_path):
    settings, day, args = setup(tmp_path)
    (day / "decision.json").write_bytes(b"changed")
    output = register_incident(settings, **args)
    doc = output / "incident.json"
    payload = json.loads(doc.read_bytes())
    payload["affected_components"] = []
    atomic_write_json(doc, payload)
    manifest = json.loads((output / "manifest.json").read_bytes())
    manifest["artifact_hashes"]["incident.json"] = file_sha256(doc)
    atomic_write_json(output / "manifest.json", manifest)
    with pytest.raises(DataValidationError, match="RECONSTRUCTION"):
        validate_incident(settings, output)
    with pytest.raises(DataValidationError):
        register_incident(settings, **args)


def test_cli_registration_missing_child_and_shared_lock(tmp_path, capsys):
    settings, day, anchor = setup(tmp_path)
    (day / "explanations.md").unlink()
    config = tmp_path / "test.json"
    config.write_text(json.dumps({"paths": settings.paths.model_dump(mode="json")}))
    base = ["--config", str(config), "pipeline"]
    with production_lock(tmp_path / "runs" / ".production.lock"):
        with pytest.raises(ProductionLockError):
            register_incident(settings, **anchor)
    assert (
        main(
            [
                *base,
                "publication-incident",
                "--as-of",
                DAY,
                "--run-id",
                anchor["run_id"],
                "--receipt-sha256",
                anchor["receipt_sha256"],
            ]
        )
        == 0
    )
    output = Path(json.loads(capsys.readouterr().out)["artifact"])
    assert main([*base, "publication-incident-validate", "--artifact", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["validation"] == "PASS"
    pins = json.loads((output / "bindings.json").read_bytes())
    assert [x["path"] for x in pins if x["status"] == "MISSING"] == [DAY + "/explanations.md"]
    (day / "closed_loop_manifest.json").write_bytes(b"{}")
    assert main([*base, "publication-incident-validate", "--artifact", str(output)]) == 2
