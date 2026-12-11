"""Bounded, cutoff-aware label inputs for frozen prospective prediction keys."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import (
    SecurityIdentityResolver,
    canonicalize_security_datasets,
)
from ashare_quant.labels.builder import build_label_frame
from ashare_quant.labels.storage import LABEL_COLUMNS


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
                f"ORDER BY {column}"
            )  # noqa: S608 -- fixed internal identifiers, all external values parameterized
            inputs[name] = connection.execute(query, params).fetch_df()
    inputs = canonicalize_security_datasets(inputs, resolver)
    for name, frame in inputs.items():
        source_keys = ["exchange", "cal_date"] if name == "trade_cal" else ["trade_date", "ts_code"]
        if frame.duplicated(source_keys).any():
            raise DataValidationError(f"duplicate observation source keys: {name}")
    labels: list[pd.DataFrame] = []
    for horizon, group in candidates.groupby("horizon", sort=True):
        built = build_label_frame(
            inputs,
            settings.labels,
            str(group.signal_date.min()),
            str(group.signal_date.max()),
            (int(str(horizon)),),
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
    result = pd.concat(labels, ignore_index=True)
    return result, {**inputs, "labels": result}
