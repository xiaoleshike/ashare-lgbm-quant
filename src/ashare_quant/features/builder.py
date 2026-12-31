"""Point-in-time candidate feature matrix construction."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import (
    SecurityIdentityResolver,
    canonicalize_security_datasets,
)
from ashare_quant.data.storage import ParquetDataStore
from ashare_quant.features.adjustments import Release, active_release, apply_release, require
from ashare_quant.features.fundamentals import (
    FINANCIAL_SOURCE_SCHEMA,
    build_fundamental_features,
)
from ashare_quant.features.market import build_market_features, open_trade_dates
from ashare_quant.features.registry import BLOCKED_FEATURE_SOURCES, FEATURE_REGISTRY, FeatureSpec
from ashare_quant.features.storage import FeatureStore
from ashare_quant.universe import UniverseStore
from ashare_quant.utils.manifest import read_manifest

type DataFrame = pd.DataFrame

_FINANCIAL_DATASETS = ("fina_indicator", "income", "balancesheet", "cashflow")


@dataclass(frozen=True, slots=True)
class FeatureBuildResult:
    """Summary of one feature build run."""

    start_date: str
    end_date: str
    rows_built: int
    rows_written: int
    partitions_changed: int
    feature_count: int
    elapsed_seconds: float
    missing_value_stats: dict[str, float]
    adjustment: dict[str, object] | None = None


class FeatureBuilder:
    """Build point-in-time daily features from raw data and daily universe rows."""

    def __init__(
        self,
        raw_store: ParquetDataStore,
        universe_store: UniverseStore,
        feature_store: FeatureStore,
        settings: AppSettings,
    ) -> None:
        self._raw_store = raw_store
        self._universe_store = universe_store
        self._feature_store = feature_store
        self._settings = settings
        self._identity_resolver = SecurityIdentityResolver.from_path(
            settings.security_identity.mapping_path
        )

    def build(self, start_date: str, end_date: str) -> FeatureBuildResult:
        """Build and persist daily feature rows."""

        started = time.perf_counter()
        rows_built = 0
        rows_written = 0
        missing_counts: dict[str, int] = {}
        observed_counts: dict[str, int] = {}
        changed_partitions: set[str] = set()
        feature_count = len(registered_feature_names(FEATURE_REGISTRY))
        release = self._release()
        proof = None
        if release is not None:
            if start_date < release.effective:
                require(
                    start_date == end_date == release.metadata["through"],
                    "historical rebuild requires an isolated root",
                )
            previous = read_manifest(self._feature_store.dataset_dir)
            require(
                previous is not None or not any(self._feature_store.dataset_dir.rglob("*.parquet")),
                "existing features lack a manifest",
            )
            inputs = self._load_inputs(start_date, end_date)
            proof = apply_release(
                release,
                self._settings,
                inputs,
                feature_history_start(start_date),
                start_date,
                end_date,
                previous=previous,
                probe=True,
            )
            # Verify every requested session before writing the first month.
            _require_universe_sessions(
                inputs["universe"], inputs["trade_cal"], self._settings, start_date, end_date
            )
        for chunk_start, chunk_end in month_date_ranges(start_date, end_date):
            if release is not None:
                history = feature_history_start(chunk_start)
                window = {
                    name: frame.loc[
                        frame["cal_date" if name == "trade_cal" else "trade_date"].between(
                            history, chunk_end
                        )
                    ]
                    if name not in _FINANCIAL_DATASETS
                    else frame
                    for name, frame in inputs.items()
                }
                frame = build_feature_frame(window, self._settings, chunk_start, chunk_end)
            else:
                frame = self.preview(chunk_start, chunk_end)
            rows_built += len(frame)
            if not frame.empty:
                changed_partitions.update(frame["trade_date"].astype(str).str[:6].unique())
            if release is not None and proof is not None and "close_permit" in proof:
                from ashare_quant.features.adjustment_close import permit_for_build

                require(
                    permit_for_build(self._settings, release, start_date) == proof["close_permit"],
                    "close permit changed during build",
                )
            rows_written += self._feature_store.write(frame)
            feature_columns = feature_column_names(frame)
            feature_count = len(feature_columns) if feature_columns else feature_count
            for column in feature_columns:
                missing_counts[column] = missing_counts.get(column, 0) + int(
                    frame[column].isna().sum()
                )
                observed_counts[column] = observed_counts.get(column, 0) + len(frame)
        elapsed = time.perf_counter() - started
        missing_stats = {
            column: missing_counts[column] / observed_counts[column]
            for column in sorted(missing_counts)
            if observed_counts[column] > 0
        }
        return FeatureBuildResult(
            start_date=start_date,
            end_date=end_date,
            rows_built=rows_built,
            rows_written=rows_written,
            partitions_changed=len(changed_partitions),
            feature_count=feature_count,
            elapsed_seconds=elapsed,
            missing_value_stats=missing_stats,
            adjustment=proof,
        )

    def _release(self) -> Release | None:
        if not isinstance(self._feature_store, FeatureStore):
            return None
        require(not self._feature_store.dataset_dir.is_symlink(), "redirected feature output")
        release = active_release(self._feature_store.root)
        if release is not None:
            require(
                self._raw_store.root.resolve() == self._settings.paths.parquet_store.resolve(),
                "alternate raw root",
            )
            require(
                self._universe_store.root.resolve() == self._feature_store.root.resolve(),
                "alternate universe root",
            )
        return release

    def preview(self, start_date: str, end_date: str) -> DataFrame:
        """Build feature rows in memory without writing."""

        inputs = self._load_inputs(start_date, end_date)
        release = self._release()
        if release is not None and end_date >= release.effective:
            require(start_date >= release.effective, "preview crosses a release boundary")
            apply_release(
                release,
                self._settings,
                inputs,
                feature_history_start(start_date),
                start_date,
                end_date,
                previous=read_manifest(self._feature_store.dataset_dir),
                probe=False,
            )
        return build_feature_frame(inputs, self._settings, start_date, end_date)

    def _load_inputs(self, start_date: str, end_date: str) -> dict[str, DataFrame]:
        history_start = feature_history_start(start_date)
        dated_names = ("daily", "adj_factor", "daily_basic", "index_daily", "trade_cal")
        inputs = {
            name: self._raw_store.read_dataset(get_dataset_spec(name), history_start, end_date)
            for name in dated_names
        }
        enabled_financial_sources = {
            dataset
            for spec in FEATURE_REGISTRY
            for dataset in spec.source_datasets
            if dataset in _FINANCIAL_DATASETS
        }
        for name in _FINANCIAL_DATASETS:
            source = (
                self._raw_store.read_dataset(get_dataset_spec(name), None, end_date)
                if name in enabled_financial_sources
                else pd.DataFrame()
            )
            inputs[name] = project_financial_source(source, name)
        inputs["universe"] = self._universe_store.read(history_start, end_date)
        return canonicalize_security_datasets(inputs, self._identity_resolver)


def project_financial_source(frame: DataFrame, dataset_name: str) -> DataFrame:
    """Limit identity validation to fields used by the financial feature contract."""

    schema = FINANCIAL_SOURCE_SCHEMA[dataset_name]
    return frame.loc[:, [column for column in frame.columns if column in schema]].copy()


def _require_universe_sessions(
    universe: DataFrame, calendar: DataFrame, settings: AppSettings, start: str, end: str
) -> None:
    """A missing whole market day would shorten every grouped rolling window."""
    dates = [day for day in open_trade_dates(calendar) if day <= end]
    first = next((idx for idx, day in enumerate(dates) if day >= start), None)
    if first is None:
        return
    available = (
        set(universe["trade_date"].dropna().astype(str).unique())
        if "trade_date" in universe
        else set()
    )
    # A W-day residual volatility uses W rolling betas, each consuming W
    # returns. The union needs 2W closes, including the current session.
    spec = settings.features
    lookback = max(
        1 + max((*spec.return_windows, *spec.short_windows, *spec.medium_windows), default=0),
        2 * max(spec.long_windows, default=0),
    )
    # Preserve a genuine cold start. No session after coverage starts may
    # disappear inside an active window, including the requested output.
    covered = next((idx for idx, day in enumerate(dates) if day in available), first)
    begin = max(min(covered, first), first - lookback + 1)
    missing = [day for day in dates[begin:] if day not in available]
    if missing:
        raise DataValidationError(
            f"missing Universe sessions in feature window: {len(missing)} days, first={missing[0]}"
        )


def build_feature_frame(
    inputs: dict[str, DataFrame],
    settings: AppSettings,
    start_date: str,
    end_date: str,
) -> DataFrame:
    """Build a stable feature matrix for an inclusive trade-date range."""

    if blocked := BLOCKED_FEATURE_SOURCES.intersection(inputs):
        raise DataValidationError(f"retired or research-only feature inputs: {sorted(blocked)}")
    universe = inputs["universe"]
    _require_universe_sessions(universe, inputs["trade_cal"], settings, start_date, end_date)
    market = build_market_features(
        daily=inputs["daily"],
        adj_factor=inputs["adj_factor"],
        daily_basic=inputs["daily_basic"],
        index_daily=inputs["index_daily"],
        trade_cal=inputs["trade_cal"],
        universe=universe,
        settings=settings.features,
    )
    if market.empty:
        return pd.DataFrame(columns=["trade_date", "ts_code"])
    market["trade_date"] = market["trade_date"].astype(str)
    market = market[
        (market["trade_date"] >= start_date) & (market["trade_date"] <= end_date)
    ].copy()

    keys = market[["trade_date", "ts_code"]].drop_duplicates()
    if settings.features.include_fundamentals:
        fundamentals = build_fundamental_features(
            keys,
            fina_indicator=inputs["fina_indicator"],
            income=inputs["income"],
            balancesheet=inputs["balancesheet"],
            cashflow=inputs["cashflow"],
        )
        market = market.merge(
            fundamentals, on=["trade_date", "ts_code"], how="left", suffixes=("", "_fin")
        )
        for column in fundamentals.columns:
            if column.endswith("_fin"):
                base = column.removesuffix("_fin")
                if base not in market.columns:
                    market[base] = market[column]

    output_columns = ["trade_date", "ts_code", *registered_feature_names(FEATURE_REGISTRY)]
    for column in output_columns:
        if column not in market.columns:
            market[column] = pd.NA
    return market[output_columns].sort_values(["trade_date", "ts_code"]).reset_index(drop=True)


def registered_feature_names(registry: tuple[FeatureSpec, ...]) -> list[str]:
    """Return registered feature names in declaration order."""

    return [spec.name for spec in registry]


def feature_column_names(frame: DataFrame) -> list[str]:
    """Return non-key feature columns."""

    return [column for column in frame.columns if column not in {"trade_date", "ts_code"}]


def missing_value_stats(frame: DataFrame, feature_columns: list[str]) -> dict[str, float]:
    """Return missing ratios for feature columns."""

    if frame.empty:
        return {}
    return {column: float(frame[column].isna().mean()) for column in feature_columns}


def month_date_ranges(start_date: str, end_date: str) -> list[tuple[str, str]]:
    """Return inclusive calendar-month chunks covering YYYYMMDD dates."""

    start = pd.Period(start_date[:6], freq="M")
    end = pd.Period(end_date[:6], freq="M")
    ranges: list[tuple[str, str]] = []
    for period in pd.period_range(start, end, freq="M"):
        first = max(start_date, period.start_time.strftime("%Y%m%d"))
        last = min(end_date, period.end_time.strftime("%Y%m%d"))
        ranges.append((first, last))
    return ranges


def feature_history_start(start_date: str) -> str:
    """Return a conservative raw-data start date for rolling feature warm-up."""

    start = pd.to_datetime(start_date, format="%Y%m%d")
    return (start - timedelta(days=550)).strftime("%Y%m%d")
