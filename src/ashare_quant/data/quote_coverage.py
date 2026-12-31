"""Directional, session-specific coverage from quoted securities to raw factors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ashare_quant.data.bounded_scan import validation_database
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.security_identity import SecurityIdentityResolver
from ashare_quant.data.storage import ParquetDataStore

KEYS = ["trade_date", "ts_code"]

# Only skip canonicalization for exact, unaliased, usable pairs. Raw
# primary-key uniqueness has already been checked by the dataset validators.
_NEEDS_RESOLUTION = """
    WITH paired AS (
        SELECT ts_code, trade_date, d.ts_code IS NOT NULL AS quoted,
               try_cast(a.adj_factor AS DOUBLE) AS factor
        FROM read_parquet(?, hive_partitioning=false, union_by_name=true) d
        FULL JOIN read_parquet(?, hive_partitioning=false, union_by_name=true) a
        USING (trade_date, ts_code)
    )
    SELECT 1 FROM paired
    WHERE ts_code IS NULL OR trade_date IS NULL OR ts_code = ''
       OR ts_code <> upper(trim(ts_code)) OR ts_code IN (SELECT ts_code FROM aliases)
       OR (quoted AND (factor IS NULL OR NOT isfinite(factor) OR factor <= 0))
    LIMIT 1
    """


def quote_factor_coverage(
    daily: pd.DataFrame, factors: pd.DataFrame, resolver: SecurityIdentityResolver
) -> dict[str, int]:
    """Every quote needs one usable factor. Unquoted factor keys are legitimate."""
    for name, frame, columns in (
        ("daily", daily, KEYS),
        ("adj_factor", factors, [*KEYS, "adj_factor"]),
    ):
        if (
            not set(columns).issubset(frame)
            or frame[KEYS].isna().any().any()
            or frame.ts_code.astype(str).str.strip().eq("").any()
        ):
            raise DataValidationError(f"invalid {name} columns or null quote/factor keys")
        if frame.duplicated(KEYS).any():
            raise DataValidationError(f"duplicate {name} quote/factor keys")

    quotes = resolver.canonicalize_frame(daily, "daily")
    values = resolver.canonicalize_frame(factors, "adj_factor")
    paired = quotes[KEYS].merge(
        values[[*KEYS, "adj_factor"]], on=KEYS, how="left", validate="one_to_one"
    )
    factor = pd.to_numeric(paired.adj_factor, errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    bad = paired.loc[~np.isfinite(factor) | (factor <= 0), KEYS]
    if not bad.empty:
        sample = bad.sort_values(KEYS).head(5).to_dict("records")
        raise DataValidationError(
            f"QUOTED_FACTOR_COVERAGE: missing or invalid adj_factor for daily "
            f"keys={len(bad)} sample={sample}"
        )
    return {"matched": len(paired), "unquoted_factors": len(values) - len(paired)}


def validate_quote_history(
    store: ParquetDataStore, mapping_path: Path, *, unpublished: tuple[str, ...] = ()
) -> None:
    """Compare the two trade-month stores without loading market history into memory."""
    resolver = SecurityIdentityResolver.from_path(mapping_path)
    daily = store.dataset_dir(get_dataset_spec("daily"))
    factors = store.dataset_dir(get_dataset_spec("adj_factor"))
    # A pending update may exclude only entire sessions beyond the last
    # stored factor. One factor on the day re-enables the full pairing gate.
    if unpublished and (store.max_date(get_dataset_spec("adj_factor")) or "") >= min(unpublished):
        raise DataValidationError("pending publication overlaps stored factors")
    with validation_database() as db:
        db.register(
            "aliases", pd.DataFrame({"ts_code": sorted(resolver.source_codes)}, dtype="string")
        )
        for month in sorted({p.parent.relative_to(daily) for p in daily.rglob("*.parquet")}):
            quotes = sorted(str(p) for p in (daily / month).glob("*.parquet"))
            paths = sorted(str(p) for p in (factors / month).glob("*.parquet"))
            if paths and not db.execute(_NEEDS_RESOLUTION, [quotes, paths]).fetchone():
                continue
            quoted = db.read_parquet(quotes, hive_partitioning=False, union_by_name=True).df()
            if unpublished:
                quoted = quoted.loc[~quoted.trade_date.astype(str).isin(unpublished)]
                if quoted.empty:
                    continue
            if not paths:
                raise DataValidationError(
                    f"QUOTED_FACTOR_COVERAGE: missing adj_factor partition {month}"
                )
            quote_factor_coverage(
                quoted,
                db.read_parquet(paths, hive_partitioning=False, union_by_name=True).df(),
                resolver,
            )
