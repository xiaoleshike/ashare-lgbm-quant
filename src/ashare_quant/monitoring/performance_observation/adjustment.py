"""Check the adjusted-open scale using only quoted prices inside a holding interval."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.labels.builder import add_ranking_labels

# A-share daily reference prices are quoted in cents and adj_factor to four decimals.
_HALF_CENT = 0.005
_HALF_FACTOR_UNIT = 0.00005
_SOURCE_KEY = ["ts_code", "trade_date"]
_TARGETS = [
    "entry_price",
    "exit_price",
    "stock_forward_ret",
    "benchmark_forward_ret",
    "future_excess_ret",
    "future_rank_pct",
    "future_quantile",
]
ADJUSTMENT_CONFLICT = "adjustment_chain_conflict"


def _broken_links(quotes: pd.DataFrame) -> pd.Series[bool]:
    """Check adjacent quotes, including the first quote following a suspension."""
    prior = quotes.groupby("ts_code", sort=False)[["close", "adj_factor"]].shift()
    close = prior["close"]
    previous = prior["adj_factor"]
    reference = quotes["pre_close"]
    factor = quotes["adj_factor"]
    # For a common scale, previous close * previous factor equals today's
    # reference price * today's factor. Allow both factors and the reference
    # price to round independently. The previous traded close is an exact tick.
    left = close * previous
    right = reference * factor
    tolerance = _HALF_CENT * factor + _HALF_FACTOR_UNIT * (close + reference + _HALF_CENT)
    rounding = np.finfo(float).eps * 4 * (left.abs() + right.abs())
    valid = (
        (close > 0)
        & (previous > 0)
        & (reference > 0)
        & (factor > 0)
        & np.isfinite(left)
        & np.isfinite(right)
    )
    return ~valid | ((left - right).abs() > tolerance + rounding)


def adjustment_conflicts(
    keys: pd.DataFrame, daily: pd.DataFrame, factors: pd.DataFrame
) -> pd.Series[bool]:
    """Flag incompatible links in (entry, exit], preserving order and repeated keys.

    A break on entry affects both endpoints equally. A later change back to the
    original scale does not erase an intervening contradiction in quoted evidence.
    This check neither infers an economic event nor repairs source prices.
    """
    if keys.empty:
        return pd.Series(False, index=keys.index, dtype=bool)
    has_reference = "pre_close" in daily
    fields = ["close", "pre_close"] if has_reference else []
    price_fields = [*_SOURCE_KEY, *fields]
    factor_fields = [*_SOURCE_KEY, "adj_factor"]
    if not set(price_fields).issubset(daily) or not set(factor_fields).issubset(factors):
        raise DataValidationError("missing adjustment evidence columns")
    prices = daily.loc[:, price_fields].copy()
    scales = factors.loc[:, factor_fields].copy()
    for source in (prices, scales):
        source["trade_date"] = source["trade_date"].astype(str)
        if source.duplicated(_SOURCE_KEY).any():
            raise DataValidationError("duplicate adjustment evidence keys")
    quotes = prices.merge(scales, on=_SOURCE_KEY, how="left").sort_values(_SOURCE_KEY)
    for field in [*fields, "adj_factor"]:
        quotes[field] = pd.to_numeric(quotes[field], errors="coerce").astype(float)
    factor = quotes["adj_factor"]
    invalid = ~np.isfinite(factor) | (factor <= 0)
    if has_reference:
        invalid |= _broken_links(quotes)
    else:
        # Older snapshots can lack the whole reference column. An unchanged
        # scale is comparable, but no factor transition can be verified.
        invalid |= factor.ne(factor.groupby(quotes["ts_code"], sort=False).shift())
    quotes["breaks"] = invalid.groupby(quotes["ts_code"], sort=False).cumsum()
    indexed = quotes.set_index(_SOURCE_KEY)[["breaks", "adj_factor"]]

    def endpoint(column: str) -> pd.DataFrame:
        index = pd.MultiIndex.from_arrays([keys["ts_code"], keys[column].astype(str)])
        return indexed.reindex(index).reset_index(drop=True)

    entry, exit_ = endpoint("entry_date"), endpoint("exit_date")
    broken = entry["breaks"].ne(exit_["breaks"])
    broken |= ~np.isfinite(entry["adj_factor"]) | (entry["adj_factor"] <= 0)
    broken |= keys["entry_date"].astype(str).ge(keys["exit_date"].astype(str)).to_numpy()
    return pd.Series(broken.to_numpy(), index=keys.index, dtype=bool)


def quarantine_adjustments(
    labels: pd.DataFrame,
    daily: pd.DataFrame,
    factors: pd.DataFrame,
    *,
    quantile_buckets: int | None = None,
) -> pd.DataFrame:
    """Null conflicted targets, retaining the first reason for earlier exclusions.

    Generate ranks on the complete cross-section before selecting prediction
    keys. A read-only review of a historical subset must not rank that subset.
    """
    result = labels.copy()
    if result.empty or not result["is_label_available"].any():
        return result
    affected = result["is_label_available"].eq(True) & adjustment_conflicts(result, daily, factors)
    if not affected.any():
        return result
    result.loc[affected, "is_label_available"] = False
    result.loc[affected, "label_unavailable_reason"] = ADJUSTMENT_CONFLICT
    result.loc[affected, _TARGETS] = pd.NA
    if quantile_buckets is not None:
        return add_ranking_labels(result, quantile_buckets)
    return result
