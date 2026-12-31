"""Single-lock daily production orchestration over existing service APIs."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import DEFAULT_DATASETS
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.ingestion import DataIngestionService
from ashare_quant.data.quality_logging import append_validation_results
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.data.validation import DataValidator, _memory_usage
from ashare_quant.features import FeatureBuilder, FeatureStore, FeatureValidator
from ashare_quant.governance.snapshot import GovernanceSnapshotResult
from ashare_quant.models.inference import InferenceResult, ProductionInferenceEngine
from ashare_quant.models.production_observation import (
    ProductionObservationRecorder,
    ProductionObservationResult,
)
from ashare_quant.models.shadow.schemas import ShadowPredictionResult
from ashare_quant.monitoring.performance_observation.admission import aggregate_blocker
from ashare_quant.monitoring.performance_observation.service import PerformanceObservationService
from ashare_quant.monitoring.schemas import MonitoringResult
from ashare_quant.orchestration.closed_loop import (
    ClosedLoopStage,
    artifact_hashes,
    closed_loop_stages_from_run,
    publish_closed_loop_manifest,
)
from ashare_quant.orchestration.daily import (
    AsOfResolver,
    DailyPipelineContext,
    DailyPipelineStages,
    ReadinessExecutor,
    StageResult,
    daily_pipeline_stages,
    load_upstream_manifests,
)
from ashare_quant.orchestration.freshness import GateResult
from ashare_quant.orchestration.lock import (
    DEFAULT_PRODUCTION_LOCK_PATH,
    ProductionLockError,
    production_lock,
)
from ashare_quant.orchestration.publication import (
    guard_publication,
    validate_production_publication,
)
from ashare_quant.orchestration.publication_access import report_owner
from ashare_quant.orchestration.run_manifest import (
    DEFAULT_RUNS_ROOT,
    ProductionRun,
    create_run,
    record_failure,
    record_stage_end,
    record_stage_start,
    update_closed_loop_context,
    update_run_context,
    update_run_status,
)
from ashare_quant.paper_trading import PaperTradingDailyResult
from ashare_quant.research.agent.schemas import ResearchAgentResult
from ashare_quant.research.daily_report import DailyReportResult, DailyResearchReportGenerator
from ashare_quant.research.decision_support import (
    DecisionSupportResult,
    InvestmentDecisionSupport,
)
from ashare_quant.research.explainability.engine import ExplainabilityEngine
from ashare_quant.research.explainability.schemas import ExplainabilityResult
from ashare_quant.retraining.schemas import RetrainingEvaluationResult
from ashare_quant.strategy.candidate_selector import CandidateSelectionResult, CandidateSelector
from ashare_quant.universe import UniverseBuilder, UniverseStore, UniverseValidator
from ashare_quant.utils.manifest import (
    atomic_write_json,
    parquet_artifact_statistics,
    processed_source_fingerprint,
    raw_source_fingerprints,
    utc_now_iso,
    write_build_manifest,
)

PRODUCTION_STAGE_NAMES = (
    *(stage.name for stage in daily_pipeline_stages("20000101")),
    "model_predict",
    "strategy_candidates",
    "research_report",
    "research_explain",
    "research_decision",
    "production_observation",
    "publish_production_summary",
)
CLOSED_LOOP_STAGE_NAMES = (
    "shadow_prediction",
    "monitoring",
    "retraining_evaluation",
    "research_agent",
    "governance_snapshot",
    "publish_closed_loop_manifest",
)
DRY_RUN_STAGE_NAMES = ("dry_run_validation", "manifest_planning")


class ProductionStartBusyError(ProductionLockError):
    """The outer lock was unavailable before creating a run or executing any stage."""


class ReadinessService(Protocol):
    """Read-only readiness API required by dry-run mode."""

    def check_all(self, as_of: str) -> tuple[GateResult, ...]: ...


class PaperTradingDailyRunner(Protocol):
    """Lock-free API invoked from inside the production pipeline lock."""

    def run_daily(
        self,
        as_of: str,
        *,
        production_summary_path: Path | None = None,
    ) -> PaperTradingDailyResult: ...


class ShadowPredictionRunner(Protocol):
    def predict(
        self, as_of: str, *, expected_production_run_id: str | None = None
    ) -> ShadowPredictionResult: ...


class MonitoringRunner(Protocol):
    def run(self, as_of: str) -> MonitoringResult: ...


class RetrainingEvaluationRunner(Protocol):
    def evaluate(self, as_of: str) -> RetrainingEvaluationResult: ...


class ResearchAgentRunner(Protocol):
    def generate(self, as_of: str) -> ResearchAgentResult: ...


class GovernanceSnapshotRunner(Protocol):
    def publish_daily(self, as_of: str, *, production_run_id: str) -> GovernanceSnapshotResult: ...


@dataclass(frozen=True, slots=True)
class ProductionPipelineResult:
    """Terminal result for one production pipeline attempt."""

    run: ProductionRun
    status: str
    exit_code: int
    as_of: str
    failed_stage: str | None = None
    error_message: str | None = None
    summary_path: Path | None = None


class ProductionDailyStageExecutor:
    """Invoke existing daily services directly without entering the CLI."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        config_path: Path,
        raw_store: ParquetDataStore,
        universe_store: UniverseStore,
        feature_store: FeatureStore,
    ) -> None:
        self.settings = settings
        self.config_path = config_path
        self.raw_store = raw_store
        self.universe_store = universe_store
        self.feature_store = feature_store

    def __call__(self, arguments: tuple[str, ...]) -> StageResult:
        """Dispatch one known daily stage to its existing Python service."""

        command = arguments[:2]
        if command == ("data", "update"):
            return self._data_update(arguments)
        if command == ("data", "validate"):
            return self._data_validate()
        if command == ("universe", "build"):
            return self._universe_build(_argument(arguments, "--start-date"))
        if command == ("universe", "validate"):
            return self._universe_validate(_argument(arguments, "--start-date"))
        if command == ("features", "build"):
            return self._features_build(_argument(arguments, "--start-date"))
        if command == ("features", "validate"):
            return self._features_validate(_argument(arguments, "--start-date"))
        raise ValueError(f"unsupported direct daily stage: {' '.join(arguments)}")

    def _data_update(self, arguments: tuple[str, ...]) -> StageResult:
        end_date = _optional_argument(arguments, "--end-date")
        downloads = DataIngestionService(self.settings, self.raw_store).update(
            DEFAULT_DATASETS,
            end_date,
            refresh_snapshots=False,
            repair_gaps="--repair-gaps" in arguments,
        )
        validation = DataValidator(
            self.raw_store,
            mapping_path=self.settings.security_identity.mapping_path,
            cutoff=end_date,
        ).validate_all(DEFAULT_DATASETS)
        append_validation_results(self.settings.paths.data_quality_logs, validation)
        errors = [error for result in validation if not result.ok for error in result.errors]
        warnings = tuple(warning for result in validation for warning in result.warnings)
        return StageResult(
            status="failed" if errors else "success",
            metrics={
                "datasets": [
                    {
                        "dataset": item.dataset,
                        "rows_written": item.rows_written,
                        "skipped": item.skipped,
                        "message": item.message,
                    }
                    for item in downloads
                ],
                "validation_statuses": {item.dataset: item.status for item in validation},
            },
            warnings=warnings,
            error_message=errors[0] if errors else None,
        )

    def _data_validate(self) -> StageResult:
        validation = DataValidator(
            self.raw_store, mapping_path=self.settings.security_identity.mapping_path
        ).validate_all(DEFAULT_DATASETS)
        errors = [error for result in validation if not result.ok for error in result.errors]
        return StageResult(
            status="failed" if errors else "success",
            metrics={"statuses": {item.dataset: item.status for item in validation}},
            warnings=tuple(warning for item in validation for warning in item.warnings),
            error_message=errors[0] if errors else None,
        )

    def _universe_build(self, as_of: str) -> StageResult:
        started = utc_now_iso()
        result = UniverseBuilder(self.raw_store, self.universe_store, self.settings).build(
            as_of, as_of
        )
        if not result.validation.ok:
            return StageResult(
                "failed",
                warnings=result.validation.warnings,
                error_message=result.validation.errors[0],
            )
        statistics = parquet_artifact_statistics(self.universe_store.dataset_dir)
        manifest = write_build_manifest(
            self.universe_store.dataset_dir,
            artifact_name="universe_daily",
            build_started_at=started,
            config_path=self.config_path,
            start_date=as_of,
            end_date=as_of,
            row_count=result.rows_written,
            canonical_statistics=statistics,
            partitions_changed=result.partitions_changed,
            source_fingerprints=raw_source_fingerprints(
                self.raw_store,
                (
                    "stock_basic",
                    "trade_cal",
                    "daily",
                    "daily_basic",
                    "suspend_d",
                    "stk_limit",
                    "namechange",
                ),
            ),
            extra={
                "security_identity_mapping_version": (result.security_identity_mapping_version),
                "security_identity_mapping_hash": result.security_identity_mapping_hash,
                "security_lifecycle_policy_version": result.security_lifecycle_policy_version,
                "security_lifecycle_policy_hash": result.security_lifecycle_policy_hash,
            },
        )
        return StageResult(
            "success",
            artifact_paths=(str(self.universe_store.dataset_dir),),
            metrics={
                "rows_built": result.rows_built,
                "rows_written": result.rows_written,
                "partitions_changed": result.partitions_changed,
                "artifact_manifest": manifest,
            },
            warnings=result.validation.warnings,
        )

    def _universe_validate(self, as_of: str) -> StageResult:
        result = UniverseValidator(self.universe_store).validate(as_of, as_of)
        return StageResult(
            "success" if result.ok else "failed",
            metrics={"validated_date": as_of},
            warnings=result.warnings,
            error_message=result.errors[0] if result.errors else None,
        )

    def _features_build(self, as_of: str) -> StageResult:
        started = utc_now_iso()
        result = FeatureBuilder(
            self.raw_store,
            self.universe_store,
            self.feature_store,
            self.settings,
        ).build(as_of, as_of)
        universe_statistics = parquet_artifact_statistics(self.universe_store.dataset_dir)
        sources = raw_source_fingerprints(
            self.raw_store,
            (
                "trade_cal",
                "daily",
                "adj_factor",
                "daily_basic",
                "index_daily",
                "fina_indicator",
                "income",
                "balancesheet",
                "cashflow",
            ),
        )
        sources["universe_daily"] = processed_source_fingerprint(
            self.universe_store.dataset_dir,
            rows=universe_statistics.row_count,
            partitions=universe_statistics.partition_count,
            min_date=universe_statistics.min_date,
            max_date=universe_statistics.max_date,
        )
        statistics = parquet_artifact_statistics(self.feature_store.dataset_dir)
        feature_count = len(set(statistics.column_names) - {"trade_date", "ts_code"})
        manifest = write_build_manifest(
            self.feature_store.dataset_dir,
            artifact_name="features_daily",
            build_started_at=started,
            config_path=self.config_path,
            start_date=as_of,
            end_date=as_of,
            row_count=result.rows_written,
            canonical_statistics=statistics,
            partitions_changed=result.partitions_changed,
            source_fingerprints=sources,
            extra={
                "feature_count": feature_count,
                **(
                    {"feature_adjustment": result.adjustment}
                    if result.adjustment is not None
                    else {}
                ),
                **SecurityIdentityResolver.from_path(
                    self.settings.security_identity.mapping_path
                ).provenance(),
            },
        )
        return StageResult(
            "success",
            artifact_paths=(str(self.feature_store.dataset_dir),),
            metrics={
                "rows_built": result.rows_built,
                "rows_written": result.rows_written,
                "feature_count": result.feature_count,
                "elapsed_seconds": result.elapsed_seconds,
                "artifact_manifest": manifest,
            },
        )

    def _features_validate(self, as_of: str) -> StageResult:
        result = FeatureValidator(self.feature_store).validate(as_of, as_of)
        return StageResult(
            "success" if result.ok else "failed",
            metrics={"rows": result.rows, "validated_date": as_of},
            warnings=result.warnings,
            error_message=result.errors[0] if result.errors else None,
        )


class ProductionPipeline:
    """Run the complete read-only-after-build production research workflow."""

    def __init__(
        self,
        *,
        config_path: Path,
        processed_root: Path,
        reports_root: Path,
        daily_executor: ProductionDailyStageExecutor,
        daily_stages: DailyPipelineStages,
        readiness: ReadinessService,
        readiness_executor: ReadinessExecutor,
        as_of_resolver: AsOfResolver,
        inference: ProductionInferenceEngine,
        candidates: CandidateSelector,
        research_report: DailyResearchReportGenerator,
        explainability: ExplainabilityEngine,
        decision_support: InvestmentDecisionSupport,
        observation: ProductionObservationRecorder,
        paper_trading: PaperTradingDailyRunner | None = None,
        shadow_prediction: ShadowPredictionRunner | None = None,
        monitoring: MonitoringRunner | None = None,
        performance_observation: PerformanceObservationService | None = None,
        retraining: RetrainingEvaluationRunner | None = None,
        research_agent: ResearchAgentRunner | None = None,
        governance_snapshot: GovernanceSnapshotRunner | None = None,
        runs_root: Path = DEFAULT_RUNS_ROOT,
        lock_path: Path = DEFAULT_PRODUCTION_LOCK_PATH,
    ) -> None:
        self.config_path = config_path
        self.processed_root = processed_root
        self.reports_root = reports_root
        self.daily_executor = daily_executor
        self.daily_stages = daily_stages
        self.readiness = readiness
        self.readiness_executor = readiness_executor
        self.as_of_resolver = as_of_resolver
        self.inference = inference
        self.candidates = candidates
        self.research_report = research_report
        self.explainability = explainability
        self.decision_support = decision_support
        self.observation = observation
        self.paper_trading = paper_trading
        self.shadow_prediction = shadow_prediction
        self.performance_observation = performance_observation
        self.monitoring = monitoring
        self.retraining = retraining
        self.research_agent = research_agent
        self.governance_snapshot = governance_snapshot
        self.runs_root = runs_root
        self.lock_path = lock_path

    def run(
        self,
        as_of: str,
        *,
        dry_run: bool = False,
        invocation_source: str = "manual_cli",
        scheduler_trigger_time: str | None = None,
        scheduler_invocation_id: str | None = None,
        service_execution_id: str | None = None,
        timezone: str | None = None,
    ) -> ProductionPipelineResult:
        """Execute one production date under a single lock and manifest."""

        command = f"ashare-quant pipeline production --as-of {as_of}"
        if dry_run:
            command += " --dry-run"
        with ExitStack() as scope:
            # Only this acquisition is safe to retry. Later lock errors may follow writes.
            try:
                lock = scope.enter_context(production_lock(self.lock_path, command=command))
            except ProductionLockError as error:
                raise ProductionStartBusyError(str(error)) from error
            production_stages = (
                (
                    *PRODUCTION_STAGE_NAMES[:-1],
                    "paper_trading_daily",
                    PRODUCTION_STAGE_NAMES[-1],
                )
                if self.paper_trading is not None
                else PRODUCTION_STAGE_NAMES
            )
            closed_loop_stages = tuple(
                name
                for name, enabled in (
                    ("shadow_prediction", self.shadow_prediction is not None),
                    ("performance_observation", self.performance_observation is not None),
                    ("monitoring", self.monitoring is not None),
                    ("retraining_evaluation", self.retraining is not None),
                    ("research_agent", self.research_agent is not None),
                    ("governance_snapshot", self.governance_snapshot is not None),
                )
                if enabled
            )
            if closed_loop_stages:
                production_stages = (
                    *production_stages,
                    *closed_loop_stages,
                    "publish_closed_loop_manifest",
                )
            declared_stages = DRY_RUN_STAGE_NAMES if dry_run else production_stages
            run = create_run(
                command,
                config_path=self.config_path,
                runs_root=self.runs_root,
                stages=declared_stages,
                upstream_manifests=load_upstream_manifests(self.processed_root),
                pipeline_type="production_daily",
                as_of=as_of,
                invocation_source=invocation_source,
                resolved_as_of=as_of,
                timezone=timezone,
                scheduler_trigger_time=scheduler_trigger_time,
                scheduler_invocation_id=scheduler_invocation_id,
                service_execution_id=service_execution_id,
            )
            try:
                resolved_as_of = self.as_of_resolver(as_of)
                if not dry_run:
                    # Recheck under the actual production lock, even on direct calls and retries.
                    guard_publication(self.reports_root, self.runs_root, resolved_as_of)
                    scope.enter_context(
                        report_owner(
                            lock, self.reports_root, resolved_as_of, self.runs_root, run.run_id
                        )
                    )
            except Exception as error:  # noqa: BLE001 - persist invalid-session failure.
                record_failure(run, error)
                return ProductionPipelineResult(
                    run, "failed", 2, as_of, error_message=_exception_message(error)
                )
            if dry_run:
                return self._run_dry(run, resolved_as_of)

            daily = self.daily_stages.execute(
                DailyPipelineContext(
                    run=run,
                    as_of=resolved_as_of,
                    processed_root=self.processed_root,
                    executor=self.daily_executor,
                    readiness_executor=self.readiness_executor,
                    as_of_resolver=self.as_of_resolver,
                )
            )
            if daily.status == "failed":
                return ProductionPipelineResult(
                    run,
                    "failed",
                    daily.exit_code,
                    resolved_as_of,
                    daily.failed_stage,
                    daily.error_message,
                )

            state: dict[str, Any] = {"artifacts": [], "warnings": [], "run": run}
            stages = (
                ("model_predict", lambda: self._predict(resolved_as_of, state)),
                ("strategy_candidates", lambda: self._candidates(resolved_as_of, state)),
                ("research_report", lambda: self._report(resolved_as_of)),
                ("research_explain", lambda: self._explain(resolved_as_of)),
                ("research_decision", lambda: self._decision(resolved_as_of)),
                ("production_observation", lambda: self._observation(resolved_as_of, state)),
                *(
                    (
                        (
                            "paper_trading_daily",
                            lambda: self._paper_trading(run, resolved_as_of, state),
                        ),
                    )
                    if self.paper_trading is not None
                    else ()
                ),
                (
                    "publish_production_summary",
                    lambda: self._publish_summary(run, resolved_as_of, state),
                ),
            )
            for stage_name, operation in stages:
                failure = self._execute_stage(run, stage_name, operation, state)
                if failure is not None:
                    return ProductionPipelineResult(
                        run,
                        "failed",
                        2,
                        resolved_as_of,
                        stage_name,
                        failure,
                    )
            soft_stages = (
                *(
                    (("shadow_prediction", lambda: self._shadow(run, resolved_as_of, state)),)
                    if self.shadow_prediction is not None
                    else ()
                ),
                *(
                    (
                        (
                            "performance_observation",
                            lambda: self._observe_performance(resolved_as_of, state),
                        ),
                    )
                    if self.performance_observation is not None
                    else ()
                ),
                *(
                    (("monitoring", lambda: self._monitor(resolved_as_of, state)),)
                    if self.monitoring is not None
                    else ()
                ),
                *(
                    (
                        (
                            "retraining_evaluation",
                            lambda: self._retraining(resolved_as_of, state),
                        ),
                    )
                    if self.retraining is not None
                    else ()
                ),
                *(
                    (("research_agent", lambda: self._research_agent(resolved_as_of, state)),)
                    if self.research_agent is not None
                    else ()
                ),
                *(
                    (
                        (
                            "governance_snapshot",
                            lambda: self._governance_snapshot(run, resolved_as_of, state),
                        ),
                    )
                    if self.governance_snapshot is not None
                    else ()
                ),
            )
            closed_loop_results: list[ClosedLoopStage] = []
            for stage_name, operation in soft_stages:
                closed_loop_results.append(
                    self._execute_soft_stage(run, stage_name, operation, state)
                )
            if soft_stages:
                failure = self._execute_stage(
                    run,
                    "publish_closed_loop_manifest",
                    lambda: self._closed_loop_manifest(
                        run, resolved_as_of, state, tuple(closed_loop_results)
                    ),
                    state,
                )
                if failure is not None:
                    return ProductionPipelineResult(
                        run,
                        "failed",
                        2,
                        resolved_as_of,
                        "publish_closed_loop_manifest",
                        failure,
                    )
            try:
                validate_production_publication(
                    reports_root=self.reports_root,
                    runs_root=self.runs_root,
                    as_of=resolved_as_of,
                    expected_run_id=run.run_id,
                    run_manifest_path=run.manifest_path,
                    require_successful_run=False,
                )
            except DataValidationError as error:
                record_failure(run, error, stage_name="publish_production_summary")
                return ProductionPipelineResult(
                    run,
                    "failed",
                    2,
                    resolved_as_of,
                    "publish_production_summary",
                    _exception_message(error),
                )
            update_run_status(run, "success")
            return ProductionPipelineResult(
                run,
                "success",
                0,
                resolved_as_of,
                summary_path=self.reports_root / resolved_as_of / "production_summary.json",
            )

    def _execute_soft_stage(
        self,
        run: ProductionRun,
        stage_name: str,
        operation: Callable[[], StageResult],
        state: dict[str, Any],
    ) -> ClosedLoopStage:
        """Record an optional component failure without failing Champion production."""

        record_stage_start(run, stage_name)
        started = perf_counter()
        try:
            result = operation()
            if result.status == "failed":
                raise DataValidationError(result.error_message or f"{stage_name} failed")
            _require_artifacts(result.artifact_paths)
            status = "success"
            warnings = result.warnings
            metrics = result.metrics or {}
            paths = result.artifact_paths
        except Exception as error:  # noqa: BLE001 - explicit soft component boundary.
            status = "warning"
            warning = (
                f"{stage_name} failed without blocking Champion production: "
                f"{_exception_message(error)}"
            )
            warnings = (warning,)
            metrics = {"component_status": "failed", "error": _exception_message(error)}
            paths = ()
        duration = round(perf_counter() - started, 6)
        state["artifacts"].extend(paths)
        state["warnings"].extend(warnings)
        update_run_context(run, artifact_paths=paths, warnings=warnings)
        stage = ClosedLoopStage(
            name=stage_name,
            status=status,
            artifact_paths=paths,
            artifact_hashes=artifact_hashes(paths),
            duration_seconds=duration,
            warnings=warnings,
            metrics=metrics,
        )
        record_stage_end(run, stage_name, result=stage.to_dict())
        return stage

    def _run_dry(self, run: ProductionRun, as_of: str) -> ProductionPipelineResult:
        def validate() -> StageResult:
            gates = self.readiness.check_all(as_of)
            failures = [failure for gate in gates for failure in gate.hard_failures]
            warnings = tuple(warning for gate in gates for warning in gate.warnings)
            return StageResult(
                "failed" if failures else "success",
                metrics={"gates": [gate.to_dict() for gate in gates]},
                warnings=warnings,
                error_message=failures[0] if failures else None,
            )

        expected = self._expected_artifacts(as_of)
        planned_stages = (
            [
                *PRODUCTION_STAGE_NAMES[:-1],
                "paper_trading_daily",
                PRODUCTION_STAGE_NAMES[-1],
            ]
            if self.paper_trading is not None
            else list(PRODUCTION_STAGE_NAMES)
        )
        operations = (
            ("dry_run_validation", validate),
            (
                "manifest_planning",
                lambda: StageResult(
                    "success",
                    metrics={
                        "planned_stages": planned_stages,
                        "planned_artifact_paths": list(expected),
                    },
                ),
            ),
        )
        state: dict[str, Any] = {"artifacts": [], "warnings": []}
        for stage_name, operation in operations:
            failure = self._execute_stage(run, stage_name, operation, state, verify_artifacts=False)
            if failure is not None:
                return ProductionPipelineResult(run, "failed", 2, as_of, stage_name, failure)
        update_run_status(run, "success")
        return ProductionPipelineResult(run, "success", 0, as_of)

    def _execute_stage(
        self,
        run: ProductionRun,
        stage_name: str,
        operation: Callable[[], StageResult],
        state: dict[str, Any],
        *,
        verify_artifacts: bool = True,
    ) -> str | None:
        record_stage_start(run, stage_name)
        try:
            result: StageResult = operation()
            if result.status == "failed":
                raise DataValidationError(result.error_message or f"{stage_name} failed")
            if verify_artifacts:
                _require_artifacts(result.artifact_paths)
            state["artifacts"].extend(result.artifact_paths)
            state["warnings"].extend(result.warnings)
            update_run_context(
                run,
                model_id=state.get("model_id"),
                artifact_paths=result.artifact_paths,
                warnings=result.warnings,
            )
            record_stage_end(run, stage_name, result=result.to_dict())
            return None
        except Exception as error:  # noqa: BLE001 - hard production stage boundary.
            record_failure(run, error, stage_name=stage_name)
            return _exception_message(error)

    def _predict(self, as_of: str, state: dict[str, Any]) -> StageResult:
        result: InferenceResult = self.inference.predict(as_of)
        state["model_id"] = result.model_id
        paths = tuple(
            str(result.output_dir / name)
            for name in ("predictions.parquet", "ranking.csv", "summary.json", "manifest.json")
        )
        return StageResult(
            "success",
            paths,
            {"prediction_count": result.prediction_count, "model_id": result.model_id},
        )

    def _candidates(self, as_of: str, state: dict[str, Any]) -> StageResult:
        result: CandidateSelectionResult = self.candidates.select(as_of)
        state["candidate_result"] = result
        report_dir = result.output_path.parent
        paths = (
            str(result.output_path),
            str(report_dir / "candidates_manifest.json"),
            str(report_dir / "candidate.csv"),
            str(report_dir / "candidates_summary.json"),
        )
        return StageResult(
            "success",
            paths,
            {
                "candidate_count": result.candidate_count,
                "filtered_counts": result.filtered_counts,
                "candidate_files_version": 2,
                "model_id": result.model_id,
            },
        )

    def _report(self, as_of: str) -> StageResult:
        result: DailyReportResult = self.research_report.generate(as_of)
        return StageResult(
            "success",
            (str(result.report_path), str(result.summary_path)),
            {"candidate_count": result.candidate_count, "model_id": result.model_id},
            result.warnings,
        )

    def _explain(self, as_of: str) -> StageResult:
        result: ExplainabilityResult = self.explainability.explain(as_of)
        return StageResult(
            "success",
            (result.json_path, result.markdown_path),
            {
                "candidate_count": result.candidate_count,
                "model_id": result.model_id,
                "method": result.method,
            },
        )

    def _decision(self, as_of: str) -> StageResult:
        result: DecisionSupportResult = self.decision_support.generate(as_of)
        return StageResult(
            "success",
            (str(result.json_path), str(result.markdown_path)),
            {"candidate_count": result.candidate_count, "model_id": result.model_id},
        )

    def _observation(self, as_of: str, state: dict[str, Any]) -> StageResult:
        result: ProductionObservationResult = self.observation.record(as_of)
        state["observation_path"] = str(result.output_path)
        return StageResult(
            "success",
            (str(result.output_path),),
            {"candidate_count": result.candidate_count, "model_id": result.model_id},
        )

    def _shadow(self, run: ProductionRun, as_of: str, state: dict[str, Any]) -> StageResult:
        if self.shadow_prediction is None:
            raise DataValidationError("shadow-prediction service is unavailable")
        result = self.shadow_prediction.predict(as_of, expected_production_run_id=run.run_id)
        state["shadow_run_id"] = str(result.shadow_run_id)
        update_closed_loop_context(run, shadow_run_id=str(result.shadow_run_id))
        paths = tuple(
            str(result.output_dir / name) for name in ("predictions.parquet", "manifest.json")
        )
        return StageResult(
            "success",
            paths,
            {
                "shadow_run_id": result.shadow_run_id,
                "prediction_rows": result.prediction_rows,
                "model_count": result.model_count,
            },
        )

    def _observe_performance(self, as_of: str, state: dict[str, Any]) -> StageResult:
        if self.performance_observation is None:
            raise DataValidationError("performance observation service unavailable")
        memory_start = _memory_usage()
        result = self.performance_observation.run(as_of)
        manifest = json.loads(result.manifest_path.read_text())
        coverage = manifest.get("coverage", {})
        audit: dict[str, Any] = {}
        if "shadow_selection" in manifest:
            timing = json.loads((result.output_dir / "metrics.json").read_bytes())["shadow_timing"]
            audit = {
                "screened": manifest["shadow_selection"]["screened"],
                "batch_timing": manifest["shadow_timing"]["counts"],
                "cumulative_timing": timing["counts"],
                "prospective_available": manifest["metrics_summary"]["available_rows"],
                "original_prospective_available": timing["available"]["ON_TIME"],
                "aggregate_blocker": aggregate_blocker(self.reports_root, as_of),
            }
        state["observation_backlog_rows"] = int(coverage.get("backlog_rows", 0))
        state["performance_observation_ready"] = True
        warnings = []
        if result.available_rows == 0:
            warnings.append("INSUFFICIENT_OBSERVATIONS: no newly available mature rows")
        if coverage.get("backlog_rows", 0):
            warnings.append(f"mature observation backlog rows={coverage['backlog_rows']}")
        return StageResult(
            "success",
            (str(result.manifest_path),),
            {
                "rows": result.observation_rows,
                "available_rows": result.available_rows,
                "coverage": coverage,
                "memory_start": memory_start,
                "memory_end": _memory_usage(),
                **audit,
            },
            tuple(warnings),
        )

    def _monitor(self, as_of: str, state: dict[str, Any]) -> StageResult:
        if self.performance_observation is not None and not state.get(
            "performance_observation_ready"
        ):
            raise DataValidationError("current performance observation failed; monitoring blocked")
        if self.monitoring is None:
            raise DataValidationError("monitoring service is unavailable")
        result = self.monitoring.run(as_of)
        state["monitor_run_id"] = str(result.run_id)
        update_closed_loop_context(run=state["run"], monitor_run_id=str(result.run_id))
        paths = tuple(
            str(result.output_dir / name)
            for name in ("health.json", "monitor_summary.json", "manifest.json")
        )
        return StageResult(
            "success",
            paths,
            {
                "monitor_run_id": result.run_id,
                "portfolio_count": result.portfolio_count,
                "alert_count": result.alert_count,
            },
        )

    def _research_agent(self, as_of: str, state: dict[str, Any]) -> StageResult:
        if self.research_agent is None:
            raise DataValidationError("research-agent service is unavailable")
        result = self.research_agent.generate(as_of)
        state["research_run_id"] = str(result.run_id)
        update_closed_loop_context(run=state["run"], research_run_id=str(result.run_id))
        paths = tuple(
            str(result.output_dir / name)
            for name in ("daily_research.md", "research_summary.json", "manifest.json")
        )
        warnings = (
            ("research agent used deterministic fallback",)
            if result.generation_mode == "deterministic_fallback"
            else ()
        )
        return StageResult(
            "success",
            paths,
            {
                "research_run_id": result.run_id,
                "generation_mode": result.generation_mode,
            },
            warnings,
        )

    def _retraining(self, as_of: str, state: dict[str, Any] | None = None) -> StageResult:
        if self.performance_observation is not None and not (state or {}).get("monitor_run_id"):
            raise DataValidationError(
                "current monitoring unavailable; retraining evaluation blocked"
            )
        if (state or {}).get("observation_backlog_rows", 0):
            raise DataValidationError("observation backlog remains; retraining evaluation blocked")
        if blocker := aggregate_blocker(self.reports_root, as_of):
            # Restricted cumulative evidence remains unusable for any request.
            # A separate evaluation can read verified ordinary rows without issuing one.
            from ashare_quant.retraining.service import RetrainingTriggerService

            if (
                blocker.startswith("SHADOW_OBSERVATION_ONLY:")
                and isinstance(self.retraining, RetrainingTriggerService)
                and self.performance_observation is not None
                and self.performance_observation.label_settings is not None
            ):
                assessment = self.retraining.evaluate_ordinary(
                    self.performance_observation.label_settings, as_of
                )
                return StageResult(
                    "success",
                    metrics={
                        "component_status": "success",
                        "evaluation_status": "EVALUATED"
                        if assessment["decisions"]
                        else "INSUFFICIENT_OBSERVATIONS",
                        "request_blocker": blocker,
                        **assessment,
                    },
                    warnings=("Ordinary rows evaluated read-only. " + blocker,),
                )
            raise DataValidationError(f"{blocker}; retraining evaluation blocked")
        if self.retraining is None:
            raise DataValidationError("retraining trigger service is unavailable")
        result = self.retraining.evaluate(as_of)
        return StageResult(
            "success",
            tuple(str(path) for path in result.request_paths),
            {
                "evaluation_status": "INSUFFICIENT_OBSERVATIONS"
                if not result.decisions
                else "EVALUATED",
                "triggered_count": result.triggered_count,
                "decisions": [
                    {
                        "model_id": decision.model_id,
                        "model_role": decision.model_role,
                        "horizon": decision.horizon,
                        "status": decision.status,
                        "reasons": list(decision.reasons),
                        "request_id": decision.request_id,
                    }
                    for decision in result.decisions
                ],
            },
            result.warnings,
        )

    def _governance_snapshot(
        self, run: ProductionRun, as_of: str, state: dict[str, Any]
    ) -> StageResult:
        if self.governance_snapshot is None:
            raise DataValidationError("governance snapshot service is unavailable")
        result = self.governance_snapshot.publish_daily(as_of, production_run_id=run.run_id)
        state["governance_snapshot_id"] = str(result.snapshot_id)
        update_closed_loop_context(run, governance_snapshot_id=str(result.snapshot_id))
        return StageResult(
            "success",
            tuple(str(path) for path in result.artifact_paths),
            {"governance_snapshot_id": result.snapshot_id},
            tuple(result.warnings),
        )

    def _closed_loop_manifest(
        self,
        run: ProductionRun,
        as_of: str,
        state: dict[str, Any],
        stages: tuple[ClosedLoopStage, ...],
    ) -> StageResult:
        all_stages = closed_loop_stages_from_run(
            run.manifest_path,
            overrides=stages,
        )
        path, closed_loop_id = publish_closed_loop_manifest(
            reports_root=self.reports_root,
            as_of=as_of,
            production_run_id=run.run_id,
            component_ids={
                "shadow_run_id": state.get("shadow_run_id"),
                "monitor_run_id": state.get("monitor_run_id"),
                "research_run_id": state.get("research_run_id"),
                "governance_snapshot_id": state.get("governance_snapshot_id"),
            },
            stages=all_stages,
            created_at=datetime.now(UTC).isoformat(),
        )
        return StageResult(
            "success",
            (str(path),),
            {"closed_loop_id": closed_loop_id},
            tuple(warning for stage in all_stages for warning in stage.warnings),
        )

    def _publish_summary(
        self, run: ProductionRun, as_of: str, state: dict[str, Any]
    ) -> StageResult:
        payload = state.get("production_summary_payload")
        if not isinstance(payload, dict):
            payload = self._production_summary_payload(run, as_of, state)
        artifact_paths = tuple(str(path) for path in payload["artifacts"])
        _require_artifacts(artifact_paths)
        summary_path = self.reports_root / as_of / "production_summary.json"
        pending_value = state.pop("pending_summary_path", None)
        if isinstance(pending_value, str):
            pending_path = Path(pending_value)
            if not pending_path.is_file():
                raise DataValidationError(f"pending production summary is missing: {pending_path}")
            pending_path.replace(summary_path)
        else:
            atomic_write_json(summary_path, payload)
        candidate_count = int(payload["candidate_count"])
        return StageResult("success", (str(summary_path),), {"candidate_count": candidate_count})

    def _production_summary_payload(
        self,
        run: ProductionRun,
        as_of: str,
        state: dict[str, Any],
        *,
        include_paper_artifacts: bool = False,
    ) -> dict[str, Any]:
        candidate_result = state.get("candidate_result")
        if not isinstance(candidate_result, CandidateSelectionResult):
            raise DataValidationError("candidate result is unavailable for production summary")
        candidates = candidate_result.candidates.sort_values(["rank", "ts_code"], kind="mergesort")
        artifact_paths = list(dict.fromkeys(state["artifacts"]))
        if include_paper_artifacts:
            paper_root = self.reports_root / "paper_trading_daily" / as_of
            artifact_paths.extend(str(paper_root / name) for name in ("report.md", "summary.json"))
            artifact_paths = list(dict.fromkeys(artifact_paths))
        return {
            "schema_version": 1,
            "artifact_name": "production_daily_summary",
            "run_id": run.run_id,
            "as_of": as_of,
            "model_id": candidate_result.model_id,
            "candidate_count": candidate_result.candidate_count,
            "top_candidates": candidates.loc[:, ["rank", "ts_code", "prediction_score"]].to_dict(
                "records"
            ),
            "artifacts": artifact_paths,
            "observation_log_path": state.get("observation_path"),
            "completed_time": datetime.now(UTC).isoformat(),
        }

    def _paper_trading(
        self,
        run: ProductionRun,
        as_of: str,
        state: dict[str, Any],
    ) -> StageResult:
        if self.paper_trading is None:
            raise DataValidationError("paper-trading service is unavailable")
        payload = self._production_summary_payload(
            run,
            as_of,
            state,
            include_paper_artifacts=True,
        )
        report_root = self.reports_root / as_of
        pending_path = report_root / f".production_summary.{run.run_id}.pending.json"
        atomic_write_json(pending_path, payload)
        state["production_summary_payload"] = payload
        state["pending_summary_path"] = str(pending_path)
        try:
            result = self.paper_trading.run_daily(
                as_of,
                production_summary_path=pending_path,
            )
        except Exception:
            pending_path.unlink(missing_ok=True)
            state.pop("pending_summary_path", None)
            raise
        return StageResult(
            "success",
            (
                str(result.report.report_path),
                str(result.report.summary_path),
            ),
            {
                "orders_written": result.rebalance.orders_written,
                "execution_rule": result.rebalance.execution_rule,
                "trades_written": result.execution.trades_written,
                "equity_rows_written": result.execution.equity_rows_written,
                "portfolio_count": result.report.portfolio_count,
            },
        )

    def _expected_artifacts(self, as_of: str) -> tuple[str, ...]:
        report_dir = self.reports_root / as_of
        return tuple(
            str(report_dir / name)
            for name in (
                "predictions.parquet",
                "ranking.csv",
                "candidates.csv",
                "daily_report.md",
                "research_summary.json",
                "explanations.json",
                "explanations.md",
                "decision.json",
                "decision_report.md",
                "production_summary.json",
            )
        )


def _argument(arguments: tuple[str, ...], name: str) -> str:
    value = _optional_argument(arguments, name)
    if value is None:
        raise ValueError(f"daily stage requires {name}")
    return value


def _optional_argument(arguments: tuple[str, ...], name: str) -> str | None:
    try:
        return arguments[arguments.index(name) + 1]
    except (ValueError, IndexError):
        return None


def _require_artifacts(paths: tuple[str, ...]) -> None:
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise DataValidationError(f"stage did not publish required artifacts: {missing}")


def _exception_message(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"
