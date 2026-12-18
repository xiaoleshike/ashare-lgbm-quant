"""Validation checks for executable forward-return labels."""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import pandas as pd

from ashare_quant.labels.storage import LabelStore
from ashare_quant.universe.storage import UniverseStore

type DataFrame = pd.DataFrame

UNAVAILABLE_REASONS: frozenset[str] = frozenset(
    {
        "entry_not_buyable",
        "exit_not_sellable",
        "entry_suspended",
        "exit_suspended",
        "entry_not_in_base_universe",
        "exit_not_in_base_universe",
        "missing_entry_price",
        "missing_exit_price",
        "missing_benchmark_price",
        "insufficient_future_calendar",
    }
)


@dataclass(frozen=True, slots=True)
class LabelValidationResult:
    """Validation result for stored or in-memory label rows."""

    ok: bool
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)


class LabelValidator:
    """Run consistency checks required by the executable label layer."""

    def __init__(
        self,
        store: LabelStore,
        quantile_buckets: int,
        universe_store: UniverseStore | None = None,
        expected_horizons: tuple[int, ...] | None = None,
    ) -> None:
        self._store = store
        self._quantile_buckets = quantile_buckets
        self._universe_store = universe_store
        self._expected_horizons = expected_horizons

    def validate(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> LabelValidationResult:
        """Validate stored labels over an optional date range."""

        frame = self._store.read(start_date, end_date)
        result = validate_label_frame(frame, self._quantile_buckets, self._expected_horizons)
        if self._universe_store is None or frame.empty:
            return result
        row_count_errors = validate_label_row_counts(
            self._store,
            self._universe_store,
            start_date,
            end_date,
            self._expected_horizons,
        )
        if not row_count_errors:
            return result
        return LabelValidationResult(
            ok=False,
            errors=(*result.errors, *row_count_errors),
            warnings=result.warnings,
        )


def validate_label_row_counts(
    label_store: LabelStore,
    universe_store: UniverseStore,
    start_date: str | None = None,
    end_date: str | None = None,
    expected_horizons: tuple[int, ...] | None = None,
) -> tuple[str, ...]:
    """Validate label row counts against eligible base-universe rows."""

    label_files = sorted(label_store.dataset_dir.glob("**/*.parquet"))
    universe_files = sorted(universe_store.dataset_dir.glob("**/*.parquet"))
    if not label_files or not universe_files:
        return ()

    label_path = str(label_store.dataset_dir / "**/*.parquet")
    universe_path = str(universe_store.dataset_dir / "**/*.parquet")
    start_filter = start_date or "00000000"
    end_filter = end_date or "99999999"
    horizon_frame = pd.DataFrame(
        {
            "horizon": pd.Series(
                list(expected_horizons) if expected_horizons is not None else [],
                dtype="int64",
            )
        }
    )
    connection = duckdb.connect(":memory:")
    try:
        connection.register("expected_horizons", horizon_frame)
        mismatch_row = connection.execute(
            """
            WITH labels AS (
              SELECT trade_date, CAST(horizon AS BIGINT) AS horizon, COUNT(*) AS label_rows
              FROM read_parquet(?)
              WHERE trade_date >= ? AND trade_date <= ?
              GROUP BY trade_date, horizon
            ),
            horizons AS (
              SELECT horizon FROM expected_horizons
              UNION
              SELECT DISTINCT horizon FROM labels WHERE NOT EXISTS (
                SELECT 1 FROM expected_horizons
              )
            ),
            universe AS (
              SELECT trade_date, COUNT(*) AS base_rows
              FROM read_parquet(?)
              WHERE trade_date >= ? AND trade_date <= ? AND in_base_universe
              GROUP BY trade_date
            ),
            expected AS (
              SELECT universe.trade_date, horizons.horizon, universe.base_rows
              FROM universe CROSS JOIN horizons
            ),
            mismatches AS (
              SELECT
                expected.trade_date,
                expected.horizon,
                expected.base_rows,
                COALESCE(labels.label_rows, 0) AS label_rows
              FROM expected
              LEFT JOIN labels
                ON expected.trade_date = labels.trade_date
               AND expected.horizon = labels.horizon
              WHERE COALESCE(labels.label_rows, 0) <> expected.base_rows
            )
            SELECT COUNT(*) FROM mismatches
            """,
            [label_path, start_filter, end_filter, universe_path, start_filter, end_filter],
        ).fetchone()
    finally:
        connection.close()
    mismatch_count = int(mismatch_row[0]) if mismatch_row is not None else 0
    if mismatch_count == 0:
        return ()
    return (
        "label row count must match in_base_universe count for every trade_date and horizon; "
        f"mismatch groups={mismatch_count}",
    )


def validate_label_frame(
    frame: DataFrame,
    quantile_buckets: int,
    expected_horizons: tuple[int, ...] | None = None,
    *,
    adjustment_policy: str | None = None,
) -> LabelValidationResult:
    """Validate one label frame."""

    errors: list[str] = []
    warnings: list[str] = []
    if frame.empty:
        errors.append("labels are empty or not built")
        return LabelValidationResult(ok=False, errors=tuple(errors), warnings=tuple(warnings))

    required_columns = {
        "trade_date",
        "ts_code",
        "horizon",
        "entry_date",
        "exit_date",
        "stock_forward_ret",
        "benchmark_forward_ret",
        "future_excess_ret",
        "future_rank_pct",
        "future_quantile",
        "is_label_available",
        "label_unavailable_reason",
    }
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        return LabelValidationResult(
            ok=False,
            errors=(f"labels are missing required columns: {missing_columns}",),
        )

    if frame.duplicated(subset=["trade_date", "ts_code", "horizon"]).any():
        duplicate_count = int(frame.duplicated(subset=["trade_date", "ts_code", "horizon"]).sum())
        errors.append(f"duplicate label rows={duplicate_count}")

    if expected_horizons is not None:
        observed_horizons = set(
            pd.to_numeric(frame["horizon"], errors="coerce").dropna().astype(int)
        )
        missing_horizons = sorted(set(expected_horizons) - observed_horizons)
        if missing_horizons:
            errors.append(f"configured label horizons are missing: {missing_horizons}")

    trade_date = frame["trade_date"].astype(str)
    entry_date = frame["entry_date"].astype(str)
    exit_date = frame["exit_date"].astype(str)
    available = frame["is_label_available"].astype(bool)
    has_entry_date = entry_date.ne("") & frame["entry_date"].notna()
    has_exit_date = exit_date.ne("") & frame["exit_date"].notna()

    if ((entry_date <= trade_date) & has_entry_date).any():
        errors.append("entry_date must be greater than trade_date")
    if ((exit_date <= entry_date) & has_entry_date & has_exit_date).any():
        errors.append("exit_date must be greater than entry_date")

    unavailable = ~available
    reason = frame["label_unavailable_reason"].fillna("").astype(str)
    if reason.loc[available].ne("").any():
        errors.append("available labels must have empty label_unavailable_reason")
    if reason.loc[unavailable].eq("").any():
        errors.append("unavailable labels must have label_unavailable_reason")
    # Only the replayed observation contract has a reference-price quarantine.
    allowed_reasons = UNAVAILABLE_REASONS
    if adjustment_policy == "quoted_reference_chain_v1":
        allowed_reasons = allowed_reasons | {"adjustment_chain_conflict"}
    elif adjustment_policy is not None:
        errors.append("unknown observation adjustment policy")
    unknown_reasons = sorted(set(reason.loc[unavailable]) - allowed_reasons - {""})
    if unknown_reasons:
        errors.append(f"unknown label_unavailable_reason values: {unknown_reasons}")

    for column in ("stock_forward_ret", "benchmark_forward_ret", "future_excess_ret"):
        values = pd.to_numeric(frame.loc[available, column], errors="coerce")
        if values.isna().any():
            errors.append(f"{column} must be non-null when is_label_available=true")
        if frame.loc[unavailable, column].notna().any():
            errors.append(f"{column} must be null when is_label_available=false")

    unavailable_rank = frame.loc[unavailable, "future_rank_pct"]
    unavailable_quantile = frame.loc[unavailable, "future_quantile"]
    if unavailable_rank.notna().any():
        errors.append("future_rank_pct must be null when is_label_available=false")
    if unavailable_quantile.notna().any():
        errors.append("future_quantile must be null when is_label_available=false")

    rank = pd.to_numeric(frame.loc[available, "future_rank_pct"], errors="coerce")
    if not rank.empty and (rank.isna().any() or ((rank < 0) | (rank > 1)).any()):
        errors.append("future_rank_pct must be between 0 and 1 when available")

    quantile = pd.to_numeric(frame.loc[available, "future_quantile"], errors="coerce")
    if not quantile.empty and (
        quantile.isna().any() or ((quantile < 0) | (quantile >= quantile_buckets)).any()
    ):
        errors.append("future_quantile must be in the configured bucket range when available")

    insufficient_future = reason.eq("insufficient_future_calendar")
    if insufficient_future.any():
        if available.loc[insufficient_future].any():
            errors.append("insufficient_future_calendar labels must be unavailable")
        future_return_columns = ["stock_forward_ret", "future_excess_ret"]
        if frame.loc[insufficient_future, future_return_columns].notna().any().any():
            errors.append("insufficient_future_calendar labels must not contain future returns")

    return LabelValidationResult(ok=not errors, errors=tuple(errors), warnings=tuple(warnings))
