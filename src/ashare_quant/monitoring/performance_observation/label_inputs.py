"""Bounded, cutoff-aware label inputs for frozen prospective prediction keys."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ashare_quant.config.settings import AppSettings, LabelSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import (
    SecurityIdentityResolver,
    canonicalize_security_datasets,
)
from ashare_quant.labels.builder import build_label_frame
from ashare_quant.labels.storage import LABEL_COLUMNS
from ashare_quant.models.shadow.storage import canonical_payload_hash
from ashare_quant.monitoring.performance_observation.adjustment import quarantine_adjustments
from ashare_quant.monitoring.performance_observation.hashing import frame_hash
from ashare_quant.monitoring.performance_observation.schemas import OBSERVATION_COLUMNS

type DataFrame = pd.DataFrame

UNIVERSE_EVIDENCE_COLUMNS = ("trade_date", "ts_code", "in_base_universe", "is_suspended")


def require_universe_coverage(candidates: DataFrame, universe: DataFrame) -> None:
    """Check frozen keys before label joins can turn absent flags into False."""
    missing = sorted(set(UNIVERSE_EVIDENCE_COLUMNS) - set(universe.columns))
    if missing:
        raise DataValidationError(f"UNIVERSE_COVERAGE: missing columns {missing}")
    flags = universe.loc[:, list(UNIVERSE_EVIDENCE_COLUMNS)].set_index(["trade_date", "ts_code"])
    if flags.index.has_duplicates:
        raise DataValidationError("UNIVERSE_COVERAGE: duplicate trade_date/ts_code")
    for role, date in (
        ("signal", "signal_date"),
        ("entry", "expected_entry_date"),
        ("exit", "expected_exit_date"),
    ):
        required = pd.MultiIndex.from_frame(
            candidates[[date, "ts_code"]].drop_duplicates(), names=["trade_date", "ts_code"]
        )
        # Absence is not an exclusion. An explicit False remains a usable input.
        evidence = flags.reindex(required)
        invalid = ~evidence.isin([True, False]).all(axis=1)
        if invalid.any():
            day, code = required[invalid][0]
            raise DataValidationError(
                f"UNIVERSE_COVERAGE: {role} missing or invalid evidence "
                f"trade_date={day} ts_code={code} affected_keys={int(invalid.sum())}"
            )


def build_mature_labels(
    candidates: pd.DataFrame,
    *,
    as_of: str,
    raw_root: Path,
    processed_root: Path,
    settings: AppSettings,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build only pending mature keys; caller holds the production writer lock.

    Returned input bytes are published with the observation, never into canonical
    labels_forward. The signal population is frozen before consulting outcomes.
    """
    if candidates.empty:
        empty = pd.DataFrame(columns=LABEL_COLUMNS)
        return empty, {"labels": empty}
    if settings.labels.delay_unsellable_exit:
        raise DataValidationError("prospective observation requires ordinary fixed-horizon exits")
    start = str(candidates.signal_date.min())
    end = str(candidates.expected_exit_date.max())
    if end > as_of:
        raise DataValidationError("observation label inputs exceed maturity cutoff")
    resolver = SecurityIdentityResolver.from_path(settings.security_identity.mapping_path)
    codes = resolver.source_codes_for(set(candidates.ts_code.astype(str)))
    inputs: dict[str, pd.DataFrame] = {}
    with duckdb.connect() as connection:
        connection.register("selected_codes", pd.DataFrame({"ts_code": sorted(codes)}))
        for name in ("trade_cal", "daily", "adj_factor", "stk_limit", "index_daily", "universe"):
            root = processed_root / "universe_daily" if name == "universe" else raw_root / name
            files = [str(path) for path in sorted(root.glob("**/*.parquet"))]
            if not files:
                raise DataValidationError(f"observation label input missing: {name}")
            column = "cal_date" if name == "trade_cal" else "trade_date"
            restriction = ""
            params: list[object] = [files, start, end]
            if name == "index_daily":
                restriction = " AND ts_code=?"
                params.append(settings.labels.benchmark_index_code)
            elif name != "trade_cal":
                restriction = " AND ts_code IN (SELECT ts_code FROM selected_codes)"
            query = (
                f"SELECT * FROM read_parquet(?, hive_partitioning=false, union_by_name=true) "  # noqa: S608
                f"WHERE CAST({column} AS VARCHAR) BETWEEN ? AND ?{restriction} "
                f"ORDER BY {column}, {'exchange' if name == 'trade_cal' else 'ts_code'}"
            )  # noqa: S608 -- fixed internal identifiers, all external values parameterized
            inputs[name] = connection.execute(query, params).fetch_df()
    inputs = canonicalize_security_datasets(inputs, resolver)
    for name, frame in inputs.items():
        source_keys = ["exchange", "cal_date"] if name == "trade_cal" else ["trade_date", "ts_code"]
        if frame.duplicated(source_keys).any():
            raise DataValidationError(f"duplicate observation source keys: {name}")
    require_universe_coverage(candidates, inputs["universe"])
    result = labels_from_inputs(candidates, inputs, settings.labels)
    return result, {**inputs, "labels": result}


def labels_from_inputs(
    candidates: DataFrame, inputs: dict[str, DataFrame], policy: LabelSettings
) -> DataFrame:
    """Generate and independently replay the mature keys from the frozen inputs."""
    labels: list[pd.DataFrame] = []
    for horizon, group in candidates.groupby("horizon", sort=True):
        built = build_label_frame(
            inputs,
            policy,
            str(group.signal_date.min()),
            str(group.signal_date.max()),
            (int(str(horizon)),),
        )
        built = quarantine_adjustments(
            built,
            inputs["daily"],
            inputs["adj_factor"],
            quantile_buckets=policy.quantile_buckets,
        )
        keys = (
            group[["signal_date", "ts_code"]]
            .drop_duplicates()
            .rename(columns={"signal_date": "trade_date"})
        )
        # A missing signal Universe row blocks publication rather than dropping a prediction.
        selected = keys.merge(
            built, on=["trade_date", "ts_code"], how="left", validate="one_to_one"
        )
        if selected.horizon.isna().any():
            raise DataValidationError("frozen prediction keys lack signal Universe label rows")
        labels.append(selected.loc[:, list(LABEL_COLUMNS)])
    return pd.concat(labels, ignore_index=True)


def _join_labels(
    candidates: DataFrame,
    labels: DataFrame,
    observation_as_of: str,
) -> DataFrame:
    if candidates.empty:
        return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))
    selected_labels = labels.loc[
        :,
        [
            "trade_date",
            "ts_code",
            "horizon",
            "entry_date",
            "exit_date",
            "future_excess_ret",
            "is_label_available",
            "label_unavailable_reason",
        ],
    ].copy()
    selected_labels = selected_labels.rename(columns={"trade_date": "signal_date"})
    for column in ("signal_date", "ts_code", "entry_date", "exit_date"):
        selected_labels[column] = selected_labels[column].astype(str)
    selected_labels["horizon"] = pd.to_numeric(selected_labels["horizon"], errors="raise").astype(
        int
    )
    if selected_labels.duplicated(["signal_date", "ts_code", "horizon"]).any():
        raise DataValidationError("labels_forward contains duplicate observation keys")
    merged = candidates.merge(
        selected_labels,
        on=["signal_date", "ts_code", "horizon"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if merged["_merge"].ne("both").any():
        missing = int(merged["_merge"].ne("both").sum())
        raise DataValidationError(f"mature prospective labels are missing; rows={missing}")
    if (
        merged["entry_date"].ne(merged["expected_entry_date"])
        | merged["exit_date"].ne(merged["expected_exit_date"])
    ).any():
        raise DataValidationError("label entry/exit dates violate trade_cal maturity contract")
    available = merged["is_label_available"].fillna(False).astype(bool)
    returns = pd.to_numeric(merged["future_excess_ret"], errors="coerce")
    if not np.isfinite(returns.loc[available].to_numpy(dtype=float)).all():
        raise DataValidationError(
            "available mature labels contain null or non-finite future_excess_ret"
        )
    if returns.loc[~available].notna().any():
        raise DataValidationError("unavailable mature labels contain future_excess_ret")
    reason = merged["label_unavailable_reason"].fillna("").astype(str)
    if reason.loc[~available].eq("").any():
        raise DataValidationError("unavailable mature labels lack a reason")
    merged["label_status"] = np.where(available, "available", reason)
    merged["future_excess_ret"] = returns
    merged["observation_as_of"] = observation_as_of
    merged["observation_id"] = [
        canonical_payload_hash(
            dict(model_id=str(model), signal_date=str(day), ts_code=str(code), horizon=int(horizon))
        )
        for model, day, code, horizon in merged[
            ["model_id", "signal_date", "ts_code", "horizon"]
        ].itertuples(index=False, name=None)
    ]
    return merged


def _label_hash(labels: DataFrame) -> str:
    columns = [
        "trade_date",
        "ts_code",
        "horizon",
        "entry_date",
        "exit_date",
        "future_excess_ret",
        "is_label_available",
        "label_unavailable_reason",
    ]
    ordered = labels.loc[:, columns].sort_values(
        ["trade_date", "horizon", "ts_code"], kind="mergesort"
    )
    return frame_hash(ordered)
