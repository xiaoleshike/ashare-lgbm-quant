"""Maturity-gated prospective performance observation orchestration."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.labels.storage import LabelStore
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.monitoring.performance_observation.label_inputs import (
    _join_labels as _join_labels,
)
from ashare_quant.monitoring.performance_observation.label_inputs import (
    _label_hash as _label_hash,
)
from ashare_quant.monitoring.performance_observation.label_inputs import (
    build_mature_labels,
)
from ashare_quant.monitoring.performance_observation.lineage import (
    LINEAGE_CONTRACT,
    Lineage,
    build_model_lineage,
    merge_model_lineage,
)
from ashare_quant.monitoring.performance_observation.maturity import (
    maturity_dates,
    open_sessions,
    require_observation_session,
)
from ashare_quant.monitoring.performance_observation.metrics import (
    build_performance_metrics,
)
from ashare_quant.monitoring.performance_observation.schemas import (
    OBSERVATION_COLUMNS,
    OBSERVATION_KEY,
    SUPPORTED_HORIZONS,
    PerformanceObservationResult,
)
from ashare_quant.monitoring.performance_observation.storage import (
    load_observation_history,
    logical_observation_hash,
    observation_content_hash,
    observation_source_identity,
    publish_observation_artifact,
    read_observation_artifact,
    source_content_hash,
)
from ashare_quant.monitoring.performance_observation.timing import TimingLedger
from ashare_quant.monitoring.performance_observation.validation import (
    load_shadow_sources,
    normalize_shadow_lineage,
)
from ashare_quant.utils.manifest import config_hash, current_git_info, read_manifest

type DataFrame = pd.DataFrame


class PerformanceObservationService:
    """Join mature prospective predictions to immutable realized labels."""

    def __init__(
        self,
        *,
        raw_root: Path,
        processed_root: Path,
        reports_root: Path,
        config_path: Path,
        runs_root: Path = Path("runs"),
        label_settings: AppSettings | None = None,
        batch_signal_dates: int = 8,
    ) -> None:
        self.raw_store = ParquetDataStore(raw_root)
        self.label_store = LabelStore(processed_root)
        self.reports_root = reports_root
        self.config_path = config_path
        self.runs_root = runs_root
        self.label_settings = label_settings
        self.processed_root = processed_root
        if batch_signal_dates < 1:
            raise ValueError("batch_signal_dates must be positive")
        self.batch_signal_dates = batch_signal_dates

    def run(self, observation_as_of: str) -> PerformanceObservationResult:
        """Publish only observations that mature for the first time by this cutoff."""

        _validate_date(observation_as_of)
        destination = self.reports_root / "performance_observation" / observation_as_of
        timing = TimingLedger(self.reports_root, self.runs_root)
        if self.label_settings is not None:
            existing = read_observation_artifact(destination)
            if existing is not None:
                rows, manifest = existing
                if manifest.get("schema_version") != 2:
                    raise DataValidationError("legacy observation date cannot be upgraded in place")
                if manifest.get("config_hash") != config_hash(self.config_path):
                    raise DataValidationError("observation configuration changed")
                timing.audit(rows, manifest)
                return PerformanceObservationResult(
                    observation_as_of,
                    len(rows),
                    int(rows.label_status.eq("available").sum()),
                    destination,
                    destination / "manifest.json",
                    idempotent=True,
                )
        calendar = self.raw_store.read_dataset(get_dataset_spec("trade_cal"))
        sessions = open_sessions(calendar)
        require_observation_session(sessions, observation_as_of)
        maturity_sessions = tuple(date for date in sessions if date <= observation_as_of)
        shadow, shadow_manifests, shadow_hashes = load_shadow_sources(
            reports_root=self.reports_root,
            runs_root=self.runs_root,
            observation_as_of=observation_as_of,
            **(
                {
                    "signal_cutoff": maturity_sessions[-7]
                    if len(maturity_sessions) >= 7
                    else "00000000"
                }
                if self.label_settings is not None
                else {}
            ),
        )
        shadow = normalize_shadow_lineage(shadow)
        if shadow.empty:
            raise DataValidationError("no prospective shadow predictions are available")

        output_root = self.reports_root / "performance_observation"
        output_dir = output_root / observation_as_of
        lineage: Lineage = {}
        history, history_hashes = load_observation_history(
            output_root,
            lineage=lineage,
            timing=timing,
            before_or_on=observation_as_of,
            exclude_date=observation_as_of,
        )
        for model in lineage.values():
            for signal in model["signals"].values():
                if "source_key" in signal and (
                    shadow_hashes.get(signal["source_key"]) != signal["source_sha256"]
                ):
                    raise DataValidationError("previously observed shadow source changed")
        candidates = _expand_horizons(shadow)
        candidates = _attach_maturity(
            candidates,
            sessions=maturity_sessions,
            observation_as_of=observation_as_of,
        )
        backlog_rows = 0
        total_mature_rows = len(candidates)
        previously_observed_rows = 0
        if self.label_settings is not None:
            if not history.empty:
                seen = pd.MultiIndex.from_frame(history[list(OBSERVATION_KEY)])
                candidates = candidates.loc[
                    ~pd.MultiIndex.from_frame(candidates[list(OBSERVATION_KEY)]).isin(seen)
                ].copy()
            previously_observed_rows = total_mature_rows - len(candidates)
            dates = sorted(candidates.signal_date.astype(str).unique())
            selected_dates = dates[: self.batch_signal_dates]
            backlog_rows = int((~candidates.signal_date.isin(selected_dates)).sum())
            candidates = candidates.loc[candidates.signal_date.isin(selected_dates)].copy()
        mature_signal_dates = set(candidates["signal_date"].astype(str))
        shadow_hashes = {
            source_key: digest
            for source_key, digest in shadow_hashes.items()
            if source_key.split(":", 1)[0] in mature_signal_dates
        }
        shadow_manifests = [
            manifest
            for manifest in shadow_manifests
            if str(manifest.get("source_signal_date")) in mature_signal_dates
        ]
        model_lineage = build_model_lineage(shadow, shadow_manifests, shadow_hashes)
        source_frames: dict[str, DataFrame] | None = None
        if self.label_settings is None:
            labels = self._load_labels(candidates)
        else:
            labels, source_frames = build_mature_labels(
                candidates,
                as_of=observation_as_of,
                raw_root=self.raw_store.root,
                processed_root=self.processed_root,
                settings=self.label_settings,
            )
        built = _join_labels(candidates, labels, observation_as_of)
        new_rows = _enforce_append_only(built, history)
        new_rows = (
            new_rows.loc[:, list(OBSERVATION_COLUMNS)]
            .sort_values(list(OBSERVATION_KEY), kind="mergesort")
            .reset_index(drop=True)
        )
        combined = pd.concat([history, new_rows], ignore_index=True)
        observation_hash = logical_observation_hash(new_rows)
        manifest = self._manifest(
            observation_as_of=observation_as_of,
            observations=new_rows,
            observation_hash=observation_hash,
            shadow_manifests=shadow_manifests,
            model_lineage=model_lineage,
            shadow_hashes=shadow_hashes,
            history_hashes=history_hashes,
            calendar=maturity_sessions,
            labels=labels,
        )

        if source_frames is not None:
            assert self.label_settings is not None
            manifest["schema_version"] = 2
            manifest["label_generation"] = {
                "contract": "frozen_keys_cutoff_inputs_v1",
                "settings": self.label_settings.labels.model_dump(mode="json"),
                "input_hashes": {
                    name: source_content_hash(frame) for name, frame in source_frames.items()
                },
            }
            manifest["coverage"] = {
                "total_mature_rows": total_mature_rows,
                "previously_observed_rows": previously_observed_rows,
                "new_mature_rows": len(new_rows),
                "backlog_rows": backlog_rows,
                "available_rows": int(new_rows.label_status.eq("available").sum()),
                "reason_counts": new_rows.label_status.value_counts().to_dict(),
            }
        else:
            manifest["timing_sessions"] = list(maturity_sessions)
        merge_model_lineage(lineage, manifest, new_rows)
        manifest["shadow_timing"] = timing.audit(new_rows, manifest)
        metrics = build_performance_metrics(timing.eligible(combined))
        metrics["shadow_timing"] = timing.summary()
        manifest["metrics_summary"] = {
            "available_rows": metrics["available_rows"],
            "model_horizon_groups": len(metrics["models"]),
            "timing_hash": metrics["shadow_timing"]["timing_hash"],
        }
        manifest["source_identity_hash"] = observation_source_identity(manifest)
        existing = read_observation_artifact(output_dir)
        if existing is not None:
            existing_rows, existing_manifest = existing
            if "shadow_timing" not in existing_manifest:
                manifest.pop("shadow_timing")
                manifest["source_identity_hash"] = observation_source_identity(manifest)
            # Legacy manual batches did not sign the daily lineage extension.
            if "lineage_contract" not in existing_manifest:
                manifest["source_identity_hash"] = observation_source_identity(
                    {k: v for k, v in manifest.items() if k != "lineage_contract"}
                )
            if (
                existing_manifest.get("observation_hash") != observation_hash
                or existing_manifest.get("source_identity_hash") != manifest["source_identity_hash"]
            ):
                raise DataValidationError(
                    "existing performance observation has different immutable content"
                )
            return PerformanceObservationResult(
                observation_as_of,
                len(existing_rows),
                int(existing_rows["label_status"].eq("available").sum()),
                output_dir,
                output_dir / "manifest.json",
                idempotent=True,
            )
        if output_dir.exists():
            raise DataValidationError(
                f"incomplete performance observation output exists: {output_dir}"
            )
        publish_observation_artifact(
            output_dir=output_dir,
            observations=new_rows,
            metrics=metrics,
            manifest=manifest,
            source_frames=source_frames,
        )
        return PerformanceObservationResult(
            observation_as_of,
            len(new_rows),
            int(new_rows["label_status"].eq("available").sum()),
            output_dir,
            output_dir / "manifest.json",
        )

    def _load_labels(self, candidates: DataFrame) -> DataFrame:
        if candidates.empty:
            return self.label_store.read("99999999", "99999999")
        start = str(candidates["signal_date"].min())
        end = str(candidates["signal_date"].max())
        horizons = sorted(pd.to_numeric(candidates["horizon"], errors="raise").astype(int).unique())
        labels = pd.concat(
            [self.label_store.read(start, end, horizon=int(horizon)) for horizon in horizons],
            ignore_index=True,
        )
        keys = candidates.loc[:, ["signal_date", "ts_code", "horizon"]].drop_duplicates()
        keys = keys.rename(columns={"signal_date": "trade_date"})
        keys["trade_date"] = keys["trade_date"].astype(str)
        keys["ts_code"] = keys["ts_code"].astype(str)
        keys["horizon"] = pd.to_numeric(keys["horizon"], errors="raise").astype(int)
        labels["trade_date"] = labels["trade_date"].astype(str)
        labels["ts_code"] = labels["ts_code"].astype(str)
        labels["horizon"] = pd.to_numeric(labels["horizon"], errors="raise").astype(int)
        labels = labels.merge(
            keys,
            on=["trade_date", "ts_code", "horizon"],
            how="inner",
            validate="one_to_one",
        )
        if labels.empty:
            raise DataValidationError(
                f"mature labels are missing for prospective signals {start}..{end}"
            )
        return labels

    def _manifest(
        self,
        *,
        observation_as_of: str,
        observations: DataFrame,
        observation_hash: str,
        shadow_manifests: list[dict[str, Any]],
        model_lineage: list[dict[str, Any]],
        shadow_hashes: dict[str, str],
        history_hashes: dict[str, str],
        calendar: tuple[str, ...],
        labels: DataFrame,
    ) -> dict[str, Any]:
        label_manifest = (
            read_manifest(self.label_store.dataset_dir) if self.label_settings is None else None
        )
        label_manifest_identity = (
            {
                "schema_version": label_manifest.get("schema_version"),
                "artifact_name": label_manifest.get("artifact_name"),
            }
            if isinstance(label_manifest, dict)
            else None
        )
        source_identity = {
            "observation_as_of": observation_as_of,
            "shadow_prediction_hashes": shadow_hashes,
            "history_observation_hashes": history_hashes,
            "calendar_hash": canonical_payload_hash(calendar),
            "label_hash": _label_hash(labels),
            "label_manifest_identity": label_manifest_identity,
            "config_hash": config_hash(self.config_path),
        }
        git = current_git_info()
        return {
            "schema_version": 1,
            "artifact_name": "performance_observation",
            "observation_as_of": observation_as_of,
            "observation_hash": observation_hash,
            "row_count": len(observations),
            "available_rows": int(observations["label_status"].eq("available").sum()),
            "model_ids": sorted(observations["model_id"].astype(str).unique()),
            "lineage_contract": LINEAGE_CONTRACT,
            "model_lineage": model_lineage,
            "horizons": sorted(
                pd.to_numeric(observations["horizon"], errors="coerce")
                .dropna()
                .astype(int)
                .unique()
                .tolist()
            ),
            "maturity_through": observation_as_of,
            "shadow_prediction_hashes": shadow_hashes,
            "shadow_run_ids": sorted(
                {str(manifest.get("shadow_run_id")) for manifest in shadow_manifests}
            ),
            "production_run_ids": sorted(
                {str(manifest.get("production_run_id")) for manifest in shadow_manifests}
            ),
            "history_observation_hashes": history_hashes,
            "label_hash": source_identity["label_hash"],
            "label_manifest_identity": label_manifest_identity,
            "calendar_hash": source_identity["calendar_hash"],
            "git_commit": git["commit"],
            "git_dirty": git["dirty"],
            "config_hash": config_hash(self.config_path),
            "generated_at": datetime.now(UTC).isoformat(),
            "access_policy": "prospective_production",
            "contracts": {
                "labels_used_only_after_maturity": True,
                "historical_predictions_used": False,
                "inference_called": False,
                "backtest_called": False,
                "paper_trading_called": False,
                "registry_modified": False,
            },
        }


def _expand_horizons(shadow: DataFrame) -> DataFrame:
    ordinary = shadow.loc[shadow.model_role.ne("multi_horizon_ensemble")].copy()
    ordinary["horizon"] = pd.to_numeric(ordinary.native_horizon, errors="raise").astype(int)
    ensemble = shadow.loc[shadow.model_role.eq("multi_horizon_ensemble")].merge(
        pd.DataFrame({"horizon": SUPPORTED_HORIZONS}), how="cross"
    )
    result = pd.concat([ordinary, ensemble], ignore_index=True)
    result["signal_date"] = result.trade_date.astype(str)
    if not set(result.horizon).issubset(SUPPORTED_HORIZONS):
        raise DataValidationError("unsupported prospective horizon")
    if result.duplicated(list(OBSERVATION_KEY)).any():
        raise DataValidationError("expanded shadow predictions contain duplicate identities")
    return result


def _attach_maturity(
    frame: DataFrame,
    *,
    sessions: tuple[str, ...],
    observation_as_of: str,
) -> DataFrame:
    records: list[dict[str, object]] = []
    for (signal_date, horizon), group in frame.groupby(["signal_date", "horizon"], sort=True):
        resolved_signal_date = str(signal_date)
        resolved_horizon = int(str(horizon))
        try:
            entry_date, exit_date = maturity_dates(
                sessions,
                resolved_signal_date,
                resolved_horizon,
            )
        except DataValidationError as error:
            if "cannot determine maturity" in str(error):
                continue
            raise
        if exit_date > observation_as_of:
            continue
        working = group.copy()
        working["expected_entry_date"] = entry_date
        working["expected_exit_date"] = exit_date
        records.extend(
            {str(column): value for column, value in record.items()}
            for record in working.to_dict("records")
        )
    if not records:
        return frame.iloc[:0].assign(
            expected_entry_date=pd.Series(dtype=str),
            expected_exit_date=pd.Series(dtype=str),
        )
    return pd.DataFrame.from_records(records)


def _enforce_append_only(current: DataFrame, history: DataFrame) -> DataFrame:
    if history.empty:
        return current
    historical = {
        tuple(row[column] for column in OBSERVATION_KEY): observation_content_hash(row)
        for _, row in history.iterrows()
    }
    keep: list[bool] = []
    for _, row in current.iterrows():
        key = tuple(row[column] for column in OBSERVATION_KEY)
        previous = historical.get(key)
        if previous is None:
            keep.append(True)
            continue
        if previous != observation_content_hash(row):
            raise DataValidationError(f"append-only observation content changed for identity={key}")
        keep.append(False)
    return current.loc[keep].copy()


def _validate_date(value: str) -> None:
    if len(value) != 8 or not value.isdigit():
        raise DataValidationError(f"performance observation as_of must use YYYYMMDD: {value}")
