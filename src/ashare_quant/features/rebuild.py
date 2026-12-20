"""Retrospective feature repair with original prediction keys and archived financials."""

from __future__ import annotations

import pandas as pd

from ashare_quant.config.settings import AppSettings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.features.adjustments import KEYS
from ashare_quant.features.builder import _require_universe_sessions, feature_history_start
from ashare_quant.features.market import build_market_features
from ashare_quant.features.registry import FEATURE_REGISTRY

ARCHIVED_FINANCIALS = ("debt_to_assets", "current_ratio", "ocf_to_profit")
REGISTERED = tuple(spec.name for spec in FEATURE_REGISTRY)


def rebuild_market_day(
    settings: AppSettings,
    as_of: str,
    market_inputs: dict[str, pd.DataFrame],
    archive: pd.DataFrame,
) -> pd.DataFrame:
    """Rebuild one close from authenticated inputs, never re-date financial revisions."""
    start = feature_history_start(as_of)
    window: dict[str, pd.DataFrame] = {}
    for name in ("daily", "adj_factor", "daily_basic", "trade_cal", "index_daily", "universe"):
        frame = market_inputs[name]
        column = "cal_date" if name == "trade_cal" else "trade_date"
        if not frame[column].between(start, as_of).all():
            frame = frame.loc[frame[column].between(start, as_of)]
        window[name] = frame
    universe = window["universe"]
    _require_universe_sessions(universe, window["trade_cal"], settings, as_of, as_of)
    expected = universe.loc[universe.trade_date.eq(as_of), KEYS]
    if expected.empty or expected.duplicated(KEYS).any():
        raise DataValidationError("absent or duplicate rebuild Universe keys")
    market = build_market_features(**window, settings=settings.features)
    market_fields = [name for name in REGISTERED if name not in ARCHIVED_FINANCIALS]
    if not set(market_fields).issubset(market) or not set(ARCHIVED_FINANCIALS).issubset(archive):
        raise DataValidationError("rebuild lacks a required feature column")
    prior = archive.loc[archive.trade_date.eq(as_of), [*KEYS, *ARCHIVED_FINANCIALS]]
    current = market.loc[market.trade_date.eq(as_of), [*KEYS, *market_fields]]
    keys = pd.MultiIndex.from_frame(expected).sort_values()
    for source in (prior, current):
        if not keys.equals(pd.MultiIndex.from_frame(source[KEYS]).sort_values()):
            raise DataValidationError("rebuild keys differ from the archived Universe")
    result = current.merge(prior, on=KEYS, validate="1:1")
    return result[[*KEYS, *REGISTERED]].sort_values(KEYS, ignore_index=True)
