"""Maturity-gated prospective performance observation orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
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
from ashare_quant.monitoring.performance_observation.admission import (
    Reviews,
    bindings,
    input_generation,
    rebuild,
    require_roots,
    verify_bindings,
)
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
    _verify_frozen_batch,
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
    _shadow_days,
    load_shadow_sources,
    normalize_shadow_lineage,
)
from ashare_quant.orchestration.lock import (
    configured_production_lock_path,
    production_lock,
    production_snapshot,
)
from ashare_quant.orchestration.publication_access import _check_stage, _owner
from ashare_quant.utils.manifest import config_hash, current_git_info, read_manifest

type DataFrame = pd.DataFrame


@dataclass
class _Recovery:
    apply_sha256: str | None
    generation: str = ""
    report: dict[str, Any] = field(default_factory=dict)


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

        s = self.label_settings
        if s is None or not s.production.shadow_observation_qualifications:
            return self._run(observation_as_of, {})
        self._require_configured_roots(s)
        active = _owner(self.reports_root, observation_as_of)
        if (
            not active
            or active.lock.path.absolute()
            != configured_production_lock_path(s.paths.runs).absolute()
        ):
            raise DataValidationError("qualified observation requires production owner")
        _check_stage(active, "performance_observation")
        return self._run(
            observation_as_of,
            rebuild(s, s.production.shadow_observation_qualifications, observation_as_of),
        )

    def _require_configured_roots(self, settings: AppSettings) -> None:
        require_roots(settings, self.reports_root, self.runs_root)
        if (
            self.raw_store.root != settings.paths.parquet_store
            or self.processed_root != settings.paths.processed_data
        ):
            raise DataValidationError("qualified observation requires configured label sources")

    def recover(
        self, as_of: str, pins: tuple[str, ...], apply_sha256: str | None = None
    ) -> dict[str, Any]:
        """Preview or compare-and-append one bounded batch. Never replace a cutoff."""
        s = self.label_settings
        if s is None or not 1 <= self.batch_signal_dates <= 8:
            raise DataValidationError("recovery requires bounded frozen-label observations")
        self._require_configured_roots(s)
        _validate_date(as_of)
        root = self.reports_root / "performance_observation"
        plan = _Recovery(apply_sha256)
        with (
            production_snapshot(s.paths.runs)
            if apply_sha256 is None
            else production_lock(
                configured_production_lock_path(s.paths.runs),
                command="observation recovery " + as_of,
            )
        ):
            if root.exists() and any(
                p.is_symlink() or (p.is_dir() and (not p.name.isdigit() or p.name >= as_of))
                for p in root.iterdir()
            ):
                raise DataValidationError("observation recovery requires a new, later cutoff")
            plan.generation = input_generation(s)
            self._run(as_of, rebuild(s, pins, as_of), plan)
        return plan.report

    def _run(
        self, observation_as_of: str, reviews: Reviews, recovery: _Recovery | None = None
    ) -> PerformanceObservationResult:
        _validate_date(observation_as_of)
        destination = self.reports_root / "performance_observation" / observation_as_of
        timing = TimingLedger(self.reports_root, self.runs_root)
        if self.label_settings is not None:
            existing = read_observation_artifact(destination, reviews=reviews)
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
        output_root = self.reports_root / "performance_observation"
        output_dir = output_root / observation_as_of
        lineage: Lineage = {}
        history, history_hashes = load_observation_history(
            output_root,
            lineage=lineage,
            timing=timing,
            before_or_on=observation_as_of,
            exclude_date=observation_as_of,
            reviews=reviews,
        )
        cutoff = maturity_sessions[-7] if len(maturity_sessions) >= 7 else "00000000"
        if reviews:
            assert self.label_settings is not None
            _check_calendar(
                self.raw_store, self.label_settings, maturity_sessions, self.reports_root
            )
            selection = _select_pending(
                self.reports_root,
                self.runs_root,
                maturity_sessions,
                cutoff,
                history,
                reviews,
                self.batch_signal_dates,
            )
            shadow, shadow_manifests, shadow_hashes = (
                selection.shadow,
                selection.manifests,
                selection.hashes,
            )
            candidates = selection.candidates
            total_mature_rows = selection.total
            previously_observed_rows = len(history)
            backlog_rows = total_mature_rows - len(history) - len(candidates)
            if recovery is not None:
                recovery.report.update(
                    qualification_counts=selection.counts,
                    qualifications=bindings(reviews, set(reviews)),
                    shadow_inventory_hash=canonical_payload_hash(shadow_hashes),
                )
        else:
            shadow, shadow_manifests, shadow_hashes = load_shadow_sources(
                reports_root=self.reports_root,
                runs_root=self.runs_root,
                observation_as_of=observation_as_of,
                **({"signal_cutoff": cutoff} if self.label_settings is not None else {}),
            )
            shadow = normalize_shadow_lineage(shadow)
            if shadow.empty:
                raise DataValidationError("no prospective shadow predictions are available")
            candidates = _attach_maturity(
                _expand_horizons(shadow),
                sessions=maturity_sessions,
                observation_as_of=observation_as_of,
            )
            backlog_rows = 0
            total_mature_rows = len(candidates)
            previously_observed_rows = 0
        for model in lineage.values():
            for signal in model["signals"].values():
                if "source_key" in signal and (
                    shadow_hashes.get(signal["source_key"]) != signal["source_sha256"]
                ):
                    raise DataValidationError("previously observed shadow source changed")
        if self.label_settings is not None and not reviews:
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
        new_rows = built if reviews else _enforce_append_only(built, history)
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
        if recovery is not None:
            # Planning inputs are not grants for this batch or later scheduled runs.
            manifest["shadow_selection"] = {
                "policy": "oldest_pending_signal_first_v1",
                "batch_signal_dates": self.batch_signal_dates,
                "shadow_inventory_hash": recovery.report["shadow_inventory_hash"],
                "screened": {
                    day: dict(
                        artifact_id=r["artifact_id"],
                        manifest_sha256=r["review_manifest_sha256"],
                        decision_hash=r["decision_hash"],
                        **recovery.report["qualification_counts"][day],
                    )
                    for day, r in reviews.items()
                },
            }
        if selected := bindings(reviews, mature_signal_dates):
            manifest["shadow_qualifications"] = selected
            verify_bindings(self.reports_root, new_rows, manifest, reviews)
        metrics = build_performance_metrics(timing.eligible(combined))
        metrics["shadow_timing"] = timing.summary()
        manifest["metrics_summary"] = {
            "available_rows": metrics["available_rows"],
            "model_horizon_groups": len(metrics["models"]),
            "timing_hash": metrics["shadow_timing"]["timing_hash"],
        }
        manifest["source_identity_hash"] = observation_source_identity(manifest)
        if recovery is not None:
            from ashare_quant.monitoring.performance.aggregation import aggregate_performance
            from ashare_quant.monitoring.performance.validation import (
                validate_observation_frame,
                validate_source_manifest,
            )

            assert source_frames is not None
            if new_rows.empty:
                raise DataValidationError("no unobserved mature keys to recover")
            _verify_frozen_batch(new_rows, manifest, source_frames)
            validate_source_manifest(manifest, observation_as_of)
            validate_observation_frame(combined, observation_as_of)
            monitor, _, _ = aggregate_performance(timing.eligible(combined), lineage)
            assert self.label_settings is not None
            if input_generation(self.label_settings) != recovery.generation:
                raise DataValidationError("observation input generation changed during recovery")
            recovery.report.update(
                as_of=observation_as_of,
                selected_signal_dates=sorted(mature_signal_dates),
                coverage=manifest["coverage"],
                source_identity_hash=manifest["source_identity_hash"],
                observation_hash=observation_hash,
                timing_counts=manifest["shadow_timing"]["counts"],
                cumulative_timing=timing.summary()["counts"],
                monitor_groups=len(monitor),
            )
            digest = canonical_payload_hash(recovery.report)
            recovery.report.update(preview_sha256=digest, published=False)
            if recovery.apply_sha256 is None:
                return PerformanceObservationResult(
                    observation_as_of,
                    len(new_rows),
                    manifest["available_rows"],
                    output_dir,
                    output_dir / "manifest.json",
                )
            if digest != recovery.apply_sha256:
                raise DataValidationError("observation recovery preview changed")
        existing = read_observation_artifact(output_dir, reviews=reviews)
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
            reviews=reviews,
            output_dir=output_dir,
            observations=new_rows,
            metrics=metrics,
            manifest=manifest,
            source_frames=source_frames,
        )
        if recovery is not None:
            recovery.report.update(published=True, output=str(output_dir.absolute()))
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


def _check_calendar(
    store: ParquetDataStore, settings: AppSettings, sessions: tuple[str, ...], reports: Path
) -> None:
    from ashare_quant.orchestration.scheduler import calendar_flags

    start = min(p.name for p in (reports / "shadow_predictions").iterdir() if p.is_dir())
    flags = calendar_flags(store, settings.data.calendar_exchange, start, sessions[-1])
    for day in pd.date_range(start, sessions[-1]).strftime("%Y%m%d"):
        if flags.get(day) != (day in sessions):
            raise DataValidationError(f"CALENDAR_UNVERIFIED: {day}")


@dataclass
class _Selection:
    shadow: DataFrame
    manifests: list[dict[str, Any]]
    hashes: dict[str, str]
    candidates: DataFrame
    total: int
    counts: dict[str, dict[str, int]]


def _select_pending(
    reports: Path,
    runs: Path,
    sessions: tuple[str, ...],
    cutoff: str,
    history: DataFrame,
    reviews: Reviews,
    limit: int,
) -> _Selection:
    """Check every mature key; only keep full source frames for the earliest pending days."""
    prior = {str(day): group for day, group in history.groupby("signal_date", sort=False)}
    counts = {day: dict(mature=0, observed=0, selected=0) for day in reviews}
    shadows = []
    pending: list[DataFrame] = []
    manifests = []
    hashes = {}
    total = 0
    for frame, records, pins in _shadow_days(
        reports_root=reports,
        runs_root=runs,
        observation_as_of=sessions[-1],
        signal_cutoff=cutoff,
        approved=reviews,
    ):
        day = records[0]["source_signal_date"]
        hashes.update(pins)
        rows = _attach_maturity(
            _expand_horizons(frame), sessions=sessions, observation_as_of=sessions[-1]
        )
        total += len(rows)
        old = prior.pop(day, None)
        if day in counts:
            counts[day]["mature"] = len(rows)
        if old is not None:
            if day in counts:
                counts[day]["observed"] = len(old)
            keys = list(OBSERVATION_KEY)
            original = rows.set_index(keys)
            previous = old.set_index(keys)
            columns = [
                "prediction_score",
                "rank",
                "score_percentile",
                "prediction_hash",
                "production_run_id",
                "shadow_run_id",
                "feature_hash",
                "universe_hash",
                "expected_entry_date",
                "expected_exit_date",
            ]
            aligned = original.reindex(previous.index)[columns].rename(
                columns={"expected_entry_date": "entry_date", "expected_exit_date": "exit_date"}
            )
            try:
                pd.testing.assert_frame_equal(
                    aligned, previous[aligned.columns], check_dtype=False, check_exact=True
                )
            except AssertionError as exc:
                raise DataValidationError(f"historical Shadow key or value changed: {day}") from exc
            rows = rows.loc[~original.index.isin(previous.index)]
        if not rows.empty and len(pending) < limit:
            shadows.append(frame)
            pending.append(rows)
            manifests.extend(records)
            if day in counts:
                counts[day]["selected"] = len(rows)
    if prior or any(day <= cutoff and day not in hashes for day in reviews):
        raise DataValidationError("missing historical or qualified Shadow date")
    if not hashes:
        raise DataValidationError("no mature Shadow source is available")
    return _Selection(
        pd.concat(shadows, ignore_index=True) if shadows else frame.iloc[:0],
        manifests,
        hashes,
        pd.concat(pending, ignore_index=True) if pending else rows.iloc[:0],
        total,
        counts,
    )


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
    records: list[DataFrame] = []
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
        records.append(working)
    if not records:
        return frame.iloc[:0].assign(
            expected_entry_date=pd.Series(dtype=str),
            expected_exit_date=pd.Series(dtype=str),
        )
    return pd.concat(records, ignore_index=True)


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
