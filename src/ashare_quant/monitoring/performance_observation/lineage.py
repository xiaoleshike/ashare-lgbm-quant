"""Model contracts are stable; the frozen prediction population belongs to a signal."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.monitoring.performance_observation.schemas import SUPPORTED_HORIZONS

type Record = dict[str, Any]
type Lineage = dict[str, Record]

LINEAGE_CONTRACT = "model_signal_lineage_v1"
_MODEL_COLUMNS = (
    "model_role",
    "model_origin",
    "feature_hash",
    "parent_model_id",
    "training_request_id",
    "training_run_id",
    "validation_run_id",
    "qualification_run_id",
    "qualification_only",
)
_SIGNAL_COLUMNS = ("production_run_id", "shadow_run_id", "prediction_hash", "universe_hash")


def _stable(raw: Record) -> Record:
    role = raw.get("model_role")
    if not raw.get("model_id") or not role or not raw.get("feature_hash"):
        raise DataValidationError("model_lineage record lacks identity")
    sources = raw.get("source_models", [])
    if not isinstance(sources, list) or not all(isinstance(v, str) and v for v in sources):
        raise DataValidationError("invalid model source list")
    qualified = raw.get("qualification_only", False)
    run_id = raw.get("qualification_run_id")
    # Ordinary retrained sidecars use JSON null; old flat observations stringified it.
    if run_id is None or (
        run_id == "None"
        and raw.get("model_origin") == "retrained_challenger"
        and "signals" not in raw
        and qualified is False
    ):
        run_id = ""
    if (
        not isinstance(qualified, bool)
        or not isinstance(run_id, str)
        or (not run_id.strip() if qualified else run_id != "")
    ):
        raise DataValidationError("invalid model qualification lineage")
    return {
        "model_id": raw["model_id"],
        **{key: raw.get(key, "") for key in _MODEL_COLUMNS},
        "model_origin": raw.get("model_origin")
        or ("champion" if role == "champion" else "research_challenger"),
        "qualification_only": qualified,
        "qualification_run_id": run_id,
        "source_models": sorted(sources),
        "fusion_method": raw.get("fusion_method"),
    }


def _projection(rows: pd.DataFrame) -> str:
    columns = ["ts_code", "prediction_score", "rank", "score_percentile"]
    return canonical_payload_hash(rows[columns].sort_values("ts_code").to_dict("records"))


def _require_columns(rows: pd.DataFrame, expected: Record, columns: tuple[str, ...]) -> None:
    for key in columns:
        if key not in expected or rows[key].isna().any() or not rows[key].eq(expected[key]).all():
            raise DataValidationError(f"performance observation {key} lineage mismatch")


def build_model_lineage(
    shadow: pd.DataFrame, manifests: list[Record], hashes: dict[str, str]
) -> list[Record]:
    """Bind complete Shadow groups before projecting them to mature horizons."""
    lineage: Lineage = {}
    sources: dict[tuple[str, str], tuple[Record, Record]] = {}
    for manifest in manifests:
        day = manifest["source_signal_date"]
        for model in manifest["models"]:
            key = (day, model["model_id"])
            if key in sources:
                raise DataValidationError("duplicate shadow model source for signal")
            sources[key] = (manifest, model)
    selected = shadow.loc[shadow.trade_date.isin({day for day, _ in sources})]
    for (day, model_id), rows in selected.groupby(["trade_date", "model_id"], sort=True):
        pair = sources.pop((str(day), str(model_id)), None)
        if pair is None:
            raise DataValidationError("shadow rows lack a model source")
        manifest, model = pair
        source_key = manifest.get("source_key", day)
        if source_key not in hashes or hashes[source_key] != manifest.get(
            "parquet_file_sha256", hashes[source_key]
        ):
            raise DataValidationError("shadow source file binding mismatch")
        identity = _stable({"feature_hash": manifest["feature_hash"], **model})
        _require_columns(rows, identity, _MODEL_COLUMNS)
        _require_columns(rows, manifest, _SIGNAL_COLUMNS)
        keys = rows[["trade_date", "ts_code"]].astype(str).sort_values("ts_code")
        if (
            keys.duplicated().any()
            or canonical_payload_hash(keys.to_dict("records")) != manifest["universe_hash"]
            or model.get("universe_hash", manifest["universe_hash"]) != manifest["universe_hash"]
        ):
            raise DataValidationError("shadow prediction keys differ from signal universe")
        record = lineage.setdefault(str(model_id), {**identity, "signals": {}})
        if _stable(record) != identity:
            raise DataValidationError(f"shadow model lineage changed: {model_id}")
        native = rows.native_horizon.drop_duplicates()
        if len(native) != 1:
            raise DataValidationError("inconsistent shadow native horizon")
        record["signals"][day] = {
            **{key: manifest[key] for key in _SIGNAL_COLUMNS},
            "native_horizon": None if pd.isna(native.iloc[0]) else int(native.iloc[0]),
            "source_key": source_key,
            "source_sha256": hashes[source_key],
            "prediction_rows": len(rows),
            "projection_hash": _projection(rows),
        }
    if sources:
        raise DataValidationError("shadow model source has no prediction rows")
    return [lineage[key] for key in sorted(lineage)]


def validate_model_lineage(frame: pd.DataFrame, model_lineage: Lineage) -> None:
    """Validate one batch, including legacy constant-pool records in their own scope."""
    for model_id, group in frame.groupby("model_id", sort=False):
        record = model_lineage.get(str(model_id))
        if record is None:
            raise DataValidationError(f"observation manifest lacks model lineage: {model_id}")
        identity = _stable(record)
        _require_columns(group, identity, _MODEL_COLUMNS)
        if identity["model_role"] == "multi_horizon_ensemble":
            if not identity["source_models"] or identity["fusion_method"] != "percentile_mean":
                raise DataValidationError("invalid ensemble observation lineage")
        if "signals" not in record:
            _require_columns(group, record, ("universe_hash",))
            continue
        for (day, horizon), rows in group.groupby(["signal_date", "horizon"], sort=False):
            signal = record["signals"].get(str(day))
            if not isinstance(signal, dict):
                raise DataValidationError("observation lacks signal lineage")
            _require_columns(rows, signal, _SIGNAL_COLUMNS)
            if (
                identity["model_role"] != "multi_horizon_ensemble"
                and signal.get("native_horizon") != horizon
            ):
                raise DataValidationError("observation horizon differs from shadow model")
            if len(rows) != signal.get("prediction_rows") or _projection(rows) != signal.get(
                "projection_hash"
            ):
                raise DataValidationError("observation differs from frozen prediction population")


def _merge_signal(previous: Record, day: str, signal: Record) -> None:
    # Old publications expose run and pool IDs but lack the per-model projection.
    prior = previous["signals"].setdefault(day, {})
    if any(prior[key] != signal[key] for key in prior.keys() & signal.keys()):
        raise DataValidationError(f"signal lineage changed across observations: {day}")
    prior.update(signal)


def merge_model_lineage(target: Lineage, manifest: Record, frame: pd.DataFrame) -> None:
    """Validate before combining: legacy Universe hashes are local to their batch."""
    records = manifest.get("model_lineage")
    if not isinstance(records, list):
        raise DataValidationError("performance observation manifest lacks model_lineage")
    if not records and (not frame.empty or manifest.get("row_count") != 0):
        raise DataValidationError("non-empty performance observation lacks model_lineage")
    contract = manifest.get("lineage_contract")
    if contract not in (None, LINEAGE_CONTRACT):
        raise DataValidationError("unsupported observation lineage contract")
    batch: Lineage = {}
    hashes = manifest.get("shadow_prediction_hashes", {})
    if not isinstance(hashes, dict):
        raise DataValidationError("invalid shadow prediction hash bindings")
    bindings: Lineage = {}
    for record in records:
        if not isinstance(record, dict):
            raise DataValidationError("invalid model_lineage record")
        identity = _stable(record)
        model_id = identity["model_id"]
        if model_id in batch or ("signals" in record) != (contract == LINEAGE_CONTRACT):
            raise DataValidationError("duplicate or incompatible model_lineage record")
        batch[model_id] = record
        previous = target.setdefault(model_id, {**identity, "signals": {}})
        if _stable(previous) != identity:
            raise DataValidationError(f"model lineage changed across observations: {model_id}")
        if contract is None:
            if not record.get("universe_hash"):
                raise DataValidationError("legacy model lacks universe_hash")
            continue
        signals = record["signals"]
        if not isinstance(signals, dict) or not signals:
            raise DataValidationError("missing model signal lineage")
        for day, signal in signals.items():
            if not isinstance(signal, dict):
                raise DataValidationError("invalid signal source")
            key = signal.get("source_key")
            if (
                not isinstance(key, str)
                or key.split(":", 1)[0] != day
                or not hashes.get(key)
                or hashes[key] != signal.get("source_sha256")
                or any(not signal.get(k) for k in _SIGNAL_COLUMNS)
            ):
                raise DataValidationError("signal source binding mismatch")
            binding = {k: signal[k] for k in _SIGNAL_COLUMNS}
            if bindings.setdefault(key, binding) != binding:
                raise DataValidationError("contradictory model identities for one shadow source")
            native = signal.get("native_horizon")
            ensemble = identity["model_role"] == "multi_horizon_ensemble"
            if (
                "native_horizon" not in signal
                or (ensemble and native is not None)
                or (not ensemble and (type(native) is not int or native not in SUPPORTED_HORIZONS))
                or previous.setdefault("native_horizon", native) != native
            ):
                raise DataValidationError(f"invalid or changed model native horizon: {model_id}")
            _merge_signal(previous, day, signal)
    if contract and (
        set(bindings) != set(hashes)
        or manifest.get("shadow_run_ids") != sorted({s["shadow_run_id"] for s in bindings.values()})
        or manifest.get("production_run_ids")
        != sorted({s["production_run_id"] for s in bindings.values()})
        or manifest.get("model_ids") != sorted(set(frame.model_id))
        or manifest.get("horizons") != sorted(set(frame.horizon))
    ):
        raise DataValidationError("observation signal inventory mismatch")
    validate_model_lineage(frame, batch)
    if contract is None:
        for (model, date), rows in frame.groupby(["model_id", "signal_date"], sort=False):
            legacy = {key: rows[key].iloc[0] for key in _SIGNAL_COLUMNS}
            _require_columns(rows, legacy, _SIGNAL_COLUMNS)
            _merge_signal(target[str(model)], str(date), legacy)
