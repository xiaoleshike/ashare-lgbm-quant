"""Shared exchange-session evidence for scheduling and Shadow qualification."""

from __future__ import annotations

from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.storage import ParquetDataStore


def calendar_flags(
    store: ParquetDataStore, exchange: str, start: str | None, end: str
) -> dict[str, bool | None]:
    """Retain explicit closures separately from missing, duplicate or invalid evidence."""
    calendar = store.read_dataset(get_dataset_spec("trade_cal"), start_date=start, end_date=end)
    if not {"exchange", "cal_date", "is_open"}.issubset(calendar.columns):
        return {}
    selected = calendar.loc[calendar["exchange"].eq(exchange), ["cal_date", "is_open"]]
    flags: dict[str, bool | None] = {}
    for day, value in selected.itertuples(index=False, name=None):
        token = str(value)
        flags[day] = (
            None if day in flags or token not in {"0", "1", "0.0", "1.0"} else token in {"1", "1.0"}
        )
    return flags
