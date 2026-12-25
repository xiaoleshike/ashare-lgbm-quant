"""Offline incident -> whole Shadow proposal -> separate field-of-use decision."""

import json
import socket
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from tests.test_production_pipeline import make_pipeline
from tests.test_shadow_predictions import _service, _write_candidate_artifact

from ashare_quant.backtest.continuous_source import payload_hash
from ashare_quant.cli import main
from ashare_quant.config import load_settings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.models.shadow import service as producer
from ashare_quant.models.shadow.schemas import ReadinessResult
from ashare_quant.models.shadow.storage import canonical_payload_hash as digest
from ashare_quant.models.shadow.storage import file_sha256, logical_prediction_hash
from ashare_quant.monitoring.performance_observation.validation import load_shadow_sources
from ashare_quant.orchestration import production, run_manifest, shadow_qualification
from ashare_quant.orchestration.lock import ProductionLockError, production_lock
from ashare_quant.orchestration.publication import guard_publication
from ashare_quant.orchestration.publication_incidents import register_incident
from ashare_quant.orchestration.shadow_qualification import propose, review, validate_qualification
from ashare_quant.utils.manifest import atomic_write_json

DAY = "20240105"
APPROVAL = "APPROVE_SHADOW_FOR_OBSERVATION"
ORIGINAL_PRODUCER = "65def8c041b0beea48059fd4fda8964b86c0716c5abbe78c98a5958ca12707c7"
C4_PRODUCER = "37751525d048d342ae17b46de581e156e6fe54727e6b2363d83ed68c33feee35"
FULL_UPDATE_PRODUCER = "9783b30369848862e45c273935ca88e313ce1f4d29b5f75cc39af3e08244a15a"


def read(path):
    return json.loads(path.read_bytes())


def calendar(settings, *, sunday=0, omit_sunday=False):
    ParquetDataStore(settings.paths.parquet_store).write(
        get_dataset_spec("trade_cal"),
        pd.DataFrame(
            dict(
                exchange=["SSE"] * 4,
                cal_date=[DAY, "20240106", "20240107", "20240108"],
                is_open=[1, 0, sunday, 1],
            )
        ).drop(index=[2] if omit_sunday else []),
    )


def fixture(tmp_path, monkeypatch, *, change="", clock="2024-01-05T11:30:00+00:00", extra_days=()):
    """Produce real temporary stage receipts; no real scores, labels or registry."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(clock).astimezone(tz or UTC)

    for module in [producer, production, run_manifest]:
        monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(producer, "current_git_info", lambda: dict(commit="a" * 40, dirty=True))
    monkeypatch.setattr(run_manifest, "current_git_info", producer.current_git_info)
    service, prototype = _service(tmp_path)
    pipeline, calls = make_pipeline(tmp_path, include_paper_trading=True)
    config = tmp_path / "config.yaml"
    atomic_write_json(
        config,
        dict(
            paths={
                name: str(tmp_path / leaf)
                for name, leaf in dict(
                    reports="reports",
                    runs="runs",
                    paper_trading="paper",
                    models="models",
                    parquet_store="raw",
                ).items()
            }
        ),
    )
    settings = load_settings(config)
    calendar(settings, omit_sunday=change == "calendar_gap")
    root = settings.paths.reports
    models = {h: _write_candidate_artifact(tmp_path, h) for h in (5, 10, 20, 60)}
    atomic_write_json(
        settings.paths.models / "registry.json",
        dict(schema_version=1, models=[m.to_dict() for m in models.values()]),
    )

    def score(model, **kwargs):
        return pd.DataFrame(
            dict(
                trade_date=[signal_day, signal_day],
                ts_code=["000001.SZ", "600000.SH"],
                prediction_score=[0.8, 0.3],
                rank=[1, 2],
            )
        )

    monkeypatch.setattr(producer, "score_challenger", score)

    def ready(day, *, expected_production_run_id):
        path = root / day / "predictions.parquet"
        frame = pd.read_parquet(path).drop(columns="model_id").assign(rank=[1, 2])
        universe = digest(frame[["trade_date", "ts_code"]].to_dict("records"))
        logical = digest(frame.to_dict("records"))
        checks = dict(
            production_manifest_exists=True,
            production_status="success",
            production_run_id=expected_production_run_id,
            champion_prediction_logical_hash=logical,
            champion_prediction_hash=file_sha256(path),
            champion_prediction_rows=len(frame),
            universe_hash=universe,
            feature_manifest_max_date=day,
            universe_manifest_max_date=day,
            challenger_model_ids={str(h): m.model_id for h, m in models.items()},
            challenger_artifacts_valid=True,
            access_policy="prospective_production",
            labels_loaded=False,
            historical_evaluation_sources_used=False,
        )
        return replace(
            prototype,
            as_of=day,
            production_run_id=expected_production_run_id,
            champion_model_id="champion-1",
            champion_predictions=frame,
            feature_hash=models[5].feature_hash,
            champion_feature_hash=models[5].feature_hash,
            champion_prediction_hash=logical,
            champion_prediction_file_hash=file_sha256(path),
            generated_at=clock,
            universe_hash=universe,
            challenger_models=models,
            challenger_manifest_hashes={
                h: digest(read(Path(m.artifact_path) / "manifest.json")) for h, m in models.items()
            },
            readiness=ReadinessResult(True, (), checks),
        )

    monkeypatch.setattr(service.readiness, "require_ready", ready)

    # Simulate inconsistent producer output BEFORE the two independent receipt pins.
    predict = service.predict

    def produce(*args, **kwargs):
        result = predict(*args, **kwargs)
        path = result.output_dir / "manifest.json"
        m = read(path)
        if change == "missing_time":
            del m["execution_generated_at"]
        if change == "logical_champion":
            m["readiness"]["checks"]["champion_prediction_logical_hash"] = "b" * 64
        if change == "physical_champion":
            m["readiness"]["checks"]["champion_prediction_hash"] = "c" * 64
        if change == "component":
            m["models"][2]["prediction_hash"] = "d" * 64
        if change == "unsafe":
            m["contracts"]["labels_loaded"] = True
        if change == "mixed_sources":
            m["models"][1]["source_models"] = ["foreign"]
        if change == "stale_coverage":
            m["readiness"]["checks"]["feature_manifest_max_date"] = "20240104"
        if change in {"universe", "ensemble", "rank", "horizon", "origin", "blank_origin"}:
            parquet = result.output_dir / "predictions.parquet"
            f = pd.read_parquet(parquet)
            role = "multi_horizon_ensemble" if change == "ensemble" else "challenger_h5"
            idx = f.index[f.model_role == role][0]
            col, value = {
                "universe": ("ts_code", "600001.SH"),
                "ensemble": ("prediction_score", 0.99),
                "rank": ("rank", 2),
                "horizon": ("native_horizon", 10),
                "origin": ("model_origin", "retrained_challenger"),
                "blank_origin": ("model_origin", ""),
            }[change]
            f.loc[idx, col] = value
            m["prediction_hash"] = logical_prediction_hash(f)
            f["prediction_hash"] = m["prediction_hash"]
            for rec in m["models"]:
                rec["prediction_hash"] = logical_prediction_hash(
                    f[f.model_role == rec["model_role"]]
                )
            f.to_parquet(parquet, index=False)
            m["parquet_file_sha256"] = file_sha256(parquet)
        atomic_write_json(path, m)
        return result

    monkeypatch.setattr(service, "predict", produce)
    pipeline.shadow_prediction = service
    signal_day = DAY
    result = pipeline.run(DAY)
    assert result.status == "success" and read(result.run.manifest_path)["shadow_run_id"]
    pin = file_sha256(root / DAY / "closed_loop" / result.run.run_id / "manifest.json")
    (root / DAY / "predictions.parquet").write_bytes(b"later production report: never load me")
    if change == "paper":
        (root / "paper_trading_daily" / DAY / "summary.json").write_bytes(b"unrelated")
    incident = register_incident(settings, as_of=DAY, run_id=result.run.run_id, receipt_sha256=pin)
    for signal_day, timestamp in extra_days:
        clock = timestamp
        calls.clear()
        extra = pipeline.run(signal_day)
        assert extra.status == "success" and read(extra.run.manifest_path)["shadow_run_id"]
    return settings, incident


def pin(folder):
    return file_sha256(folder / "manifest.json")


def decision(proposal):
    template = read(proposal / "review_template.json")
    assert len(template["decisions"]) == 1
    item = template["decisions"][0]
    assert item["decision"] is None and item["reviewed_by"] is None
    return dict(
        item,
        decision=APPROVAL,
        reviewed_by="fixture-only",
        review_reason="Synthetic whole bundle checked",
        acknowledge_dirty_source=True,
    )


def test_whole_bundle_never_unlocks_other_services(tmp_path, monkeypatch):
    s, incident = fixture(tmp_path, monkeypatch)
    before = {p: file_sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    p = propose(s, incident, pin(incident))
    assert propose(s, incident, pin(incident)) == p
    pending = validate_qualification(s, p)
    assert pending["status"] == "PENDING_HUMAN_REVIEW" and not pending["qualified_for_observation"]
    assert read(p / "decisions.json") == {"decisions": []}
    facts = read(p / "proposal.json")
    assert facts["incident_manifest_sha256"] == pin(incident) and facts["git_dirty"]
    assert facts["timing_status"] == "ON_TIME" and facts["entry_date"] == "20240108"
    assert len(facts["models"]) == 6 and facts["prediction_rows"] == 12
    assert facts["proposal_hash"] == decision(p)["proposal_hash"]
    path = review(s, p, pin(p), {"decisions": [decision(p)]})
    assert path != p and review(s, p, pin(p), {"decisions": [decision(p)]}) == path
    accepted = validate_qualification(s, path)
    assert accepted["qualified_for_observation"] and accepted["decision_hash"]
    for key in (
        "production_recovery_authorized",
        "paper_authorized",
        "execution_authorized",
        "promotion_authorized",
        "observation_write_authorized",
    ):
        assert accepted[key] is False
    assert read(path / "review_template.json") == {"decisions": []}
    assert read(path / "proposal.json") == facts
    assert all(file_sha256(k) == v for k, v in before.items())
    with pytest.raises(DataValidationError, match="INTEGRITY_CONFLICT"):
        guard_publication(s.paths.reports, s.paths.runs, DAY, allow_skip=True)
    with pytest.raises(DataValidationError, match="INTEGRITY_CONFLICT"):
        load_shadow_sources(
            reports_root=s.paths.reports, runs_root=s.paths.runs, observation_as_of="20240115"
        )
    with pytest.raises(DataValidationError):
        review(s, path, pin(path), {"decisions": [decision(p)]})


@pytest.mark.parametrize(
    "change",
    [
        "missing_time",
        "logical_champion",
        "physical_champion",
        "component",
        "unsafe",
        "universe",
        "ensemble",
        "rank",
        "horizon",
        "origin",
        "blank_origin",
        "mixed_sources",
        "stale_coverage",
        "calendar_gap",
        "paper",
    ],
)
def test_even_originally_pinned_bad_bundle_is_ineligible(tmp_path, monkeypatch, change):
    s, incident = fixture(tmp_path, monkeypatch, change=change)
    with pytest.raises(DataValidationError):
        propose(s, incident, pin(incident))


@pytest.mark.parametrize("clock", ["2024-01-08T01:30:00+00:00", "2024-01-08T01:31:00+00:00"])
def test_at_or_after_next_open_cannot_qualify(tmp_path, monkeypatch, clock):
    s, incident = fixture(tmp_path, monkeypatch, clock=clock)
    with pytest.raises(DataValidationError, match="LATE"):
        propose(s, incident, pin(incident))


def test_weekend_recovery_before_next_session_can_be_proposed(tmp_path, monkeypatch):
    s, incident = fixture(tmp_path, monkeypatch, clock="2024-01-07T11:30:00+00:00")
    p = propose(s, incident, pin(incident))
    facts = read(p / "proposal.json")
    assert facts["deadline"] == "2024-01-08T09:30:00+08:00"
    assert facts["published_at"] == "2024-01-07T19:30:00+08:00"
    assert not validate_qualification(s, p)["qualified_for_observation"]


def test_unsupported_implementation_rejected_even_with_new_id(tmp_path, monkeypatch):
    s, incident = fixture(tmp_path, monkeypatch)
    p = propose(s, incident, pin(incident))
    m = read(p / "manifest.json")
    m["logical_identity"]["implementation_hash"] = "e" * 64
    m["artifact_id"] = m["artifact_type"] + "_" + payload_hash(m["logical_identity"])[:24]
    other = p.rename(p.with_name(m["artifact_id"]))
    atomic_write_json(other / "manifest.json", m)
    with pytest.raises(DataValidationError, match="unsupported qualification producer"):
        validate_qualification(s, other)


def test_self_consistent_unknown_producer_rejected_at_both_layers(tmp_path, monkeypatch):
    s, incident = fixture(tmp_path, monkeypatch)
    with monkeypatch.context() as producer_patch:
        producer_patch.setattr(shadow_qualification, "_producer", lambda: "e" * 64)
        p = propose(s, incident, pin(incident))
        a = review(s, p, pin(p), {"decisions": [decision(p)]})
    for path in (p, a):
        with pytest.raises(DataValidationError, match="unsupported qualification producer"):
            validate_qualification(s, path)


@pytest.mark.parametrize("producer_hash", [ORIGINAL_PRODUCER, C4_PRODUCER, FULL_UPDATE_PRODUCER])
def test_legacy_qualification_retains_signed_identity(tmp_path, monkeypatch, producer_hash):
    s, incident = fixture(tmp_path, monkeypatch)
    # Produce a complete synthetic pair, including historical proposal and decision hashes.
    with monkeypatch.context() as producer_patch:
        producer_patch.setattr(shadow_qualification, "_producer", lambda: producer_hash)
        p = propose(s, incident, pin(incident))
        a = review(s, p, pin(p), {"decisions": [decision(p)]})
    before = {path: file_sha256(path) for obj in (p, a) for path in obj.iterdir()}
    signed = read(a / "summary.json")
    assert validate_qualification(s, a) == signed
    assert signed["qualified_for_observation"] and not signed["execution_authorized"]
    current = propose(s, incident, pin(incident))
    facts = read(current / "proposal.json")
    assert facts["implementation_hash"] == shadow_qualification._producer() != producer_hash
    assert facts["proposal_hash"] != signed["proposal_hash"]
    with pytest.raises(DataValidationError, match="WRONG_PROPOSAL"):
        review(s, current, pin(current), {"decisions": [decision(p)]})
    assert all(file_sha256(path) == digest for path, digest in before.items())


def test_qualification_depends_on_calendar_not_unrelated_scheduler_edits(monkeypatch):
    current = shadow_qualification._producer()
    actual = shadow_qualification.file_hash

    def simulate_change(filename):
        monkeypatch.setattr(
            shadow_qualification,
            "file_hash",
            lambda p: "a" * 64 if p.name == filename else actual(p),
        )
        return shadow_qualification._producer()

    assert simulate_change("scheduler.py") == current
    assert simulate_change("session_calendar.py") != current
    assert simulate_change("shadow_publication_evidence.py") != current


def test_new_review_keeps_original_proposal_producer(tmp_path, monkeypatch):
    s, incident = fixture(tmp_path, monkeypatch)
    with monkeypatch.context() as producer_patch:
        producer_patch.setattr(shadow_qualification, "_producer", lambda: ORIGINAL_PRODUCER)
        p = propose(s, incident, pin(incident))
    a = review(s, p, pin(p), {"decisions": [decision(p)]})
    assert read(a / "proposal.json")["implementation_hash"] == ORIGINAL_PRODUCER
    key = read(a / "manifest.json")["logical_identity"]
    assert key["implementation_hash"] == shadow_qualification._producer() != ORIGINAL_PRODUCER
    assert validate_qualification(s, a)["proposal_hash"] == decision(p)["proposal_hash"]


def test_c4_review_of_original_proposal_is_valid(tmp_path, monkeypatch):
    s, incident = fixture(tmp_path, monkeypatch)
    with monkeypatch.context() as producer_patch:
        producer_patch.setattr(shadow_qualification, "_producer", lambda: ORIGINAL_PRODUCER)
        p = propose(s, incident, pin(incident))
        producer_patch.setattr(shadow_qualification, "_producer", lambda: C4_PRODUCER)
        a = review(s, p, pin(p), {"decisions": [decision(p)]})
    assert validate_qualification(s, a)["qualified_for_observation"]


@pytest.mark.parametrize(
    ("parent_producer", "claimed_reviewer"),
    [
        (None, ORIGINAL_PRODUCER),
        (C4_PRODUCER, ORIGINAL_PRODUCER),
        (ORIGINAL_PRODUCER, FULL_UPDATE_PRODUCER),
    ],
)
def test_review_must_have_been_able_to_read_its_parent(
    tmp_path, monkeypatch, parent_producer, claimed_reviewer
):
    s, incident = fixture(tmp_path, monkeypatch)
    with monkeypatch.context() as producer_patch:
        if parent_producer:
            producer_patch.setattr(shadow_qualification, "_producer", lambda: parent_producer)
        p = propose(s, incident, pin(incident))
    a = review(s, p, pin(p), {"decisions": [decision(p)]})
    m = read(a / "manifest.json")
    m["logical_identity"]["implementation_hash"] = claimed_reviewer
    m["artifact_id"] = m["artifact_type"] + "_" + payload_hash(m["logical_identity"])[:24]
    other = a.rename(a.with_name(m["artifact_id"]))
    atomic_write_json(other / "manifest.json", m)
    with pytest.raises(DataValidationError, match="incompatible proposal producer"):
        validate_qualification(s, other)


@pytest.mark.parametrize("change", ["calendar", "reader", "rehash"])
def test_legacy_review_still_checks_reader_and_business_evidence(tmp_path, monkeypatch, change):
    s, incident = fixture(tmp_path, monkeypatch)
    with monkeypatch.context() as producer_patch:
        producer_patch.setattr(shadow_qualification, "_producer", lambda: ORIGINAL_PRODUCER)
        p = propose(s, incident, pin(incident))
        a = review(s, p, pin(p), {"decisions": [decision(p)]})
    assert validate_qualification(s, a)["qualified_for_observation"]
    if change == "calendar":
        calendar(s, sunday=1)
    elif change == "reader":
        actual = shadow_qualification.file_hash
        monkeypatch.setattr(
            shadow_qualification,
            "file_hash",
            lambda p: "a" * 64 if p.name == "session_calendar.py" else actual(p),
        )
    else:
        child = a / "summary.json"
        atomic_write_json(child, dict(read(child), promotion_authorized=True))
        m = read(a / "manifest.json")
        m["artifact_hashes"][child.name] = file_sha256(child)
        atomic_write_json(a / "manifest.json", m)
    with pytest.raises(DataValidationError, match="RECONSTRUCTION_MISMATCH"):
        validate_qualification(s, a)


def test_artifact_cannot_carry_contradictory_authority(tmp_path, monkeypatch):
    s, incident = fixture(tmp_path, monkeypatch)
    p = propose(s, incident, pin(incident))
    child = p / "decisions.json"
    child.write_text('{"decisions": [{"decision": "REJECT_SHADOW"}], "decisions": []}')
    m = read(p / "manifest.json")
    m["artifact_hashes"][child.name] = file_sha256(child)
    atomic_write_json(p / "manifest.json", m)
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_qualification(s, p)
    atomic_write_json(child, {"decisions": []})
    m["artifact_hashes"][child.name] = file_sha256(child)
    atomic_write_json(p / "manifest.json", dict(m, observation_write_authorized=True))
    with pytest.raises(DataValidationError, match="MANIFEST"):
        validate_qualification(s, p)


def test_signed_scope_and_decision_binding(tmp_path, monkeypatch):
    s, incident = fixture(tmp_path, monkeypatch)
    with pytest.raises(DataValidationError):
        propose(s, incident, "a" * 64)
    p = propose(s, incident, pin(incident))
    d = decision(p)
    for changes in [
        dict(reviewed_by="  "),
        dict(review_reason="\t"),
        dict(proposal_hash="a" * 64),
        dict(acknowledge_dirty_source=False),
        dict(decision="APPROVE_AS_EVIDENCE"),
        dict(model_id="champion-1"),
        dict(execution_authorized=True),
    ]:
        with pytest.raises(DataValidationError):
            review(s, p, pin(p), {"decisions": [{**d, **changes}]})
    for decisions in [[], [d, d]]:
        with pytest.raises(DataValidationError):
            review(s, p, pin(p), {"decisions": decisions})
    with pytest.raises(DataValidationError):
        review(s, p, "0" * 64, {"decisions": [d]})
    assert (
        len(
            {
                review(s, p, pin(p), {"decisions": [{**d, **change}]})
                for change in (
                    {},
                    dict(reviewed_by="fixture-two"),
                    dict(review_reason="other reason"),
                )
            }
        )
        == 3
    )
    for choice in ("REJECT_SHADOW", "REQUIRE_MORE_EVIDENCE"):
        declined = review(s, p, pin(p), {"decisions": [dict(d, decision=choice)]})
        result = validate_qualification(s, declined)
        assert result["status"] == choice and not result["qualified_for_observation"]
    calendar(s, sunday=1)
    with pytest.raises(DataValidationError):
        validate_qualification(s, p)
    other = propose(s, incident, pin(incident))
    assert other != p
    with pytest.raises(DataValidationError):
        review(s, other, pin(other), {"decisions": [d]})


@pytest.mark.parametrize(
    "target",
    [
        "incident",
        "receipt",
        "source",
        "weights_manifest",
        "child",
        "proposal",
        "symlink",
        "missing_calendar",
    ],
)
def test_changed_evidence_invalidates_review(tmp_path, monkeypatch, target):
    s, incident = fixture(tmp_path, monkeypatch)
    p = propose(s, incident, pin(incident))
    result = review(s, p, pin(p), {"decisions": [decision(p)]})
    root = s.paths.reports
    if target in ("child", "proposal"):
        folder = p if target == "proposal" else result
        child = folder / "summary.json"
        atomic_write_json(child, dict(read(child), execution_authorized=True))
        m = read(folder / "manifest.json")
        m["artifact_hashes"][child.name] = file_sha256(child)
        atomic_write_json(folder / "manifest.json", m)
    elif target == "incident":
        (root / DAY / "predictions.parquet").write_bytes(b"third generation")
    elif target == "receipt":
        (root / DAY / "closed_loop_manifest.json").write_text("{}")
    elif target == "weights_manifest":
        (s.paths.models / "candidate_h5" / "manifest.json").write_text("{}")
    elif target == "missing_calendar":
        (s.paths.parquet_store / "trade_cal").rename(tmp_path / "away")
    else:
        path = root / "shadow_predictions" / DAY / "predictions.parquet"
        if target == "symlink":
            path.rename(tmp_path / "copy")
            path.symlink_to(tmp_path / "copy")
        else:
            path.write_bytes(b"changed")
    with pytest.raises(DataValidationError):
        validate_qualification(s, result)


def test_cli_offline_and_lock(tmp_path, monkeypatch, capsys):
    s, incident = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(socket.socket, "connect", lambda *args: pytest.fail("network attempted"))
    base = ["--config", str(tmp_path / "config.yaml"), "pipeline"]
    args = [
        *base,
        "shadow-qualification-propose",
        "--incident",
        str(incident),
        "--incident-manifest-sha256",
        pin(incident),
    ]
    with production_lock(s.paths.runs / ".production.lock"):
        with pytest.raises(ProductionLockError):
            propose(s, incident, pin(incident))
        assert main(args) == 3
    assert main(args) == 0
    p = Path(json.loads(capsys.readouterr().out)["artifact"])
    path = tmp_path / "review.json"
    review_args = [
        *base,
        "shadow-qualification-review",
        "--proposal",
        str(p),
        "--proposal-manifest-sha256",
        pin(p),
        "--decision",
        str(path),
    ]
    body = json.dumps([decision(p)])
    path.write_text('{"decisions": [], "decisions": ' + body + "}")
    assert main(review_args) == 2
    assert "duplicate JSON key" in capsys.readouterr().err
    assert list(p.parent.iterdir()) == [p]
    atomic_write_json(path, {"decisions": [decision(p)]})
    assert main(review_args) == 0
    result = Path(json.loads(capsys.readouterr().out)["artifact"])
    assert main([*base, "shadow-qualification-validate", "--artifact", str(result)]) == 0
    assert json.loads(capsys.readouterr().out)["validation"] == "PASS"
    assert main([*base, "shadow-qualification-validate", "--artifact", str(incident)]) == 2
