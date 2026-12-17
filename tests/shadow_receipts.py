"""Synthetic, independently pinned production stage for a published test bundle."""

import json
from datetime import datetime, timedelta
from pathlib import Path

from ashare_quant.models.shadow.storage import canonical_payload_hash, file_sha256
from ashare_quant.orchestration.closed_loop import artifact_hashes
from ashare_quant.utils.manifest import atomic_write_json


def receipt(root: Path, day: str, *, at: str | None = None):
    folder = root / "shadow_predictions" / day
    data = json.loads((folder / "manifest.json").read_text())
    run = data["production_run_id"]
    ts = datetime.fromisoformat(at or day + "T12:00:00+00:00")
    paths = tuple(str(folder / name) for name in ("manifest.json", "predictions.parquet"))
    result = dict(
        name="shadow_prediction",
        status="success",
        artifact_paths=list(paths),
        artifact_hashes=artifact_hashes(paths),
        metrics={
            "shadow_run_id": data["shadow_run_id"],
            "prediction_rows": data["prediction_rows"],
        },
    )
    stage = dict(
        name="shadow_prediction",
        status="success",
        result=result,
        start_time=(ts - timedelta(seconds=4)).isoformat(),
        end_time=ts.isoformat(),
    )
    m = dict(
        schema_version=1,
        pipeline_type="production_daily",
        production_run_id=run,
        run_id=run,
        as_of=day,
        status="success",
        stages=[stage],
        shadow_run_id=data["shadow_run_id"],
        start_time=stage["start_time"],
        end_time=ts.isoformat(),
    )
    path = root.parent / "runs" / day / run / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, m)
    return path


def certify(root, rows, sessions, *, metadata=None):
    hashes = {}
    for day, group in rows.groupby("signal_date"):
        row = group.iloc[0]
        side = row.model_origin == "retrained_challenger"
        key = f"{day}:retrained:{row.model_id}" if side else day
        if side and row.qualification_only:
            key = f"{day}:qualification:{row.qualification_run_id}:{row.model_id}"
        folder = root / "shadow_predictions" / Path(*key.split(":"))
        folder.mkdir(exist_ok=True, parents=True)
        ts = day + "T12:00:00+00:00"
        parquet = folder / "predictions.parquet"
        group.to_parquet(parquet, index=False)
        hashes[key] = file_sha256(parquet)
        m = {
            k: row[k]
            for k in (
                "prediction_hash",
                "feature_hash",
                "universe_hash",
                "production_run_id",
                "shadow_run_id",
            )
        }
        m.update(
            artifact_name="shadow_prediction_bundle",
            schema_version=1,
            execution_generated_at=ts,
            prediction_rows=len(group),
            parquet_file_sha256=hashes[key],
            models=[
                {"model_id": mid, "access_policy": "prospective_production"}
                for mid in group.model_id.unique()
            ],
        )
        if side:
            m.update(
                model_id=row.model_id,
                model_origin=row.model_origin,
                qualification_only=bool(row.qualification_only),
                qualification_run_id=row.qualification_run_id,
                training_request_id=row.training_request_id,
                training_run_id=row.training_run_id,
                validation_run_id=row.validation_run_id,
            )
        atomic_write_json(folder / "manifest.json", {**m, **(metadata or {})})
        if not side:
            receipt(root, day)
        else:
            atomic_write_json(
                root / "shadow_publications" / day / f"{row.shadow_run_id}.json",
                {
                    "contract": "sidecar_publication_v1",
                    "as_of": day,
                    "shadow_run_id": row.shadow_run_id,
                    "manifest_sha256": file_sha256(folder / "manifest.json"),
                    "parquet_file_sha256": hashes[key],
                    "published_at": ts,
                },
            )
    return dict(
        timing_sessions=list(sessions),
        calendar_hash=canonical_payload_hash(sessions),
        shadow_prediction_hashes=hashes,
    )


def metric_receipts(as_of, groups):
    from ashare_quant.monitoring.performance_observation.timing import _summarize

    items = []
    for model, horizon, days, size in groups:
        for day in days:
            entry = (datetime.strptime(day, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")
            sid = "shadow-" + day
            source = dict(
                source_key=day,
                shadow_run_id=sid,
                manifest_sha256="d" * 64,
                parquet_file_sha256="b" * 64,
                run_sha256="a" * 64,
                published_at=day + "T19:30:00+08:00",
            )
            items.append(
                dict(
                    observation_as_of=as_of,
                    model_id=model,
                    signal_date=day,
                    horizon=horizon,
                    shadow_run_id=sid,
                    rows=size,
                    available=size,
                    status="ON_TIME",
                    source=source,
                    entry_date=entry,
                    deadline=datetime.strptime(entry, "%Y%m%d").strftime("%Y-%m-%dT09:30:00+08:00"),
                )
            )
    return _summarize(items)
