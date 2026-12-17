"""Point-in-time local statement notes for human review, never a model input."""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path
from typing import Any, TypeGuard

import duckdb
import pandas as pd

from ashare_quant.config.settings import DataSettings
from ashare_quant.data.datasets import get_dataset_spec
from ashare_quant.data.storage import months_in_range
from ashare_quant.features.fundamentals import (
    prepare_announced_frame,
    prepare_ocf_to_profit,
    ratio,
)

from .enrichment import _date

_FIELDS = {
    "balancesheet": ("total_liab", "total_assets"),
    "cashflow": ("n_cashflow_act",),
    "income": ("n_income",),
}
_MISSING = "未知（窗口内无可核实的信号日前披露记录）"


def _statements(
    con: duckdb.DuckDBPyConnection,
    root: Path,
    table: str,
    codes: tuple[str, ...],
    start: str,
    as_of: str,
) -> pd.DataFrame:
    """Project candidate rows before applying the feature pipeline's revision precedence."""
    paths = []
    for month in months_in_range(start, as_of):
        path = root / table / f"year={month[:4]}" / f"month={month[4:]}" / "data.parquet"
        if path.resolve() != root.resolve() / path.relative_to(root):
            raise OSError("redirected financial partition")
        if path.is_file():
            paths.append(str(path))
    if not paths:
        return pd.DataFrame()
    keys = list(get_dataset_spec(table).primary_key)
    fields = ["comp_type", *_FIELDS[table]]
    # A date alone cannot prove a same-day release was public by the signal cutoff.
    # In particular, a missing or malformed correction date must not fall back to
    # the original announcement. Check both dates and exclude stale report periods.
    query = f"""
        SELECT {", ".join([*keys, *fields])}
        FROM read_parquet(?, hive_partitioning=false, union_by_name=true)
        WHERE ts_code IN (SELECT unnest(?))
          AND report_type = '1'
          AND end_date >= ? AND end_date <= ann_date AND end_date <= f_ann_date
          AND ann_date < ? AND f_ann_date < ?
    """  # noqa: S608 -- column names from the local schema only
    frame = con.execute(query, [paths, list(codes), start, as_of, as_of]).fetch_df()
    if frame.empty:
        return frame
    for name in ("ann_date", "f_ann_date", "end_date"):
        dates = frame[name].astype(str)
        valid = pd.to_datetime(dates, format="%Y%m%d", errors="coerce").notna()
        frame = frame.loc[valid & dates.str.fullmatch("[0-9]{8}")].copy()
    if frame.empty:
        return frame
    # A contradictory duplicate under *the same revision key* cannot be resolved
    # by row order. Preserve the event as unknown so it cannot revive an old value.
    frame = frame.drop_duplicates()
    frame["conflict"] = frame.duplicated(keys, keep=False).astype(int)
    # Keep the cross-statement applicability check independent of duplicate row order.
    different_types = frame.groupby(keys, dropna=False)["comp_type"].transform(
        "nunique", dropna=False
    )
    frame.loc[different_types.gt(1), "comp_type"] = None
    prepared = prepare_announced_frame(frame, [*fields, "conflict"], table)
    return prepared.sort_values(["end_date", "availability_date"]).drop_duplicates(
        "ts_code", keep="last"
    )


def _finite(value: object) -> TypeGuard[float | int]:
    return type(value) in (float, int) and isinstance(value, (float, int)) and math.isfinite(value)


def _note(rows: dict[str, dict[str, Any]], unavailable: set[str]) -> str:
    period = max((row["end_date"] for row in rows.values()), default="")
    # Do not mix company types. A financial-sector statement or a missing
    # classification disqualifies the general-company interpretation for that period.
    compatible = all(row["comp_type"] == 1 for row in rows.values() if row["end_date"] == period)
    labels = []
    usable = {}
    for table in _FIELDS:
        row = rows.get(table)
        if table in unavailable:
            reason = "源不可读或缺列"
        elif row is None:
            reason = _MISSING
        elif row["end_date"] != period:
            reason = f"异期 {row['end_date']}"
        elif row["conflict"]:
            reason = "同版本冲突"
        elif not compatible:
            reason = "公司类型不适用或未知"
        elif row["update_flag"] not in {"0", "1"}:
            reason = "修订标记未知"
        else:
            usable[table] = row
            reason = f"披露 {row['availability_date']} 更新标记 {row['update_flag']}"
            if row["ann_date"] != row["availability_date"]:
                reason += f" 原公告 {row['ann_date']}"
        labels.append(f"{table} {reason}")
    header = (
        f"合并报表 {period or '期间未知'}，同期可核报表 {len(usable)}/3，仅限信号日前可核实记录"
    )
    balance = usable.get("balancesheet", {})
    debt = balance.get("debt_ratio")
    leverage = (
        f"{debt:.2%}"
        if _finite(debt)
        and _finite(balance["total_assets"])
        and balance["total_assets"] > 0
        and balance["total_liab"] >= 0
        else "未知（总资产须为正、负债须非负且同表可核）"
    )
    # Present a direction, not an amount with an assumed currency or display scale.
    cash = usable.get("cashflow", {}).get("n_cashflow_act")
    flow = "未知"
    if _finite(cash):
        flow = "净流入" if cash > 0 else "净流出" if cash < 0 else "为零"
    income = usable.get("income", {})
    profit, quality = income.get("n_income"), income.get("ocf_to_profit")
    conversion = (
        f"{quality:.2f} 倍"
        if _finite(quality) and _finite(profit) and profit > 0 and _finite(cash)
        else "未知（须有同期间现金流及正净利润）"
    )
    return "。".join(
        [
            header,
            "，".join(labels),
            f"资产负债率 {leverage}，经营现金流{flow}，经营净现金流/净利润 {conversion}",
        ]
    )


def collect_financial(raw_root: Path, as_of: str, codes: tuple[str, ...]) -> dict[str, str]:
    """Summarize observed consolidated statements for non-financial companies only.

    Coverage counts statements for the most recent observed report period, not
    assurance of issuer completeness. Only the standard revision window is read.
    """
    start = (_date(as_of) - timedelta(days=DataSettings().finance_revision_lookback_days)).strftime(
        "%Y%m%d"
    )
    if not codes:
        return {}
    tables: dict[str, pd.DataFrame] = {}
    unavailable = set()
    with duckdb.connect() as con:
        for table in _FIELDS:
            try:
                tables[table] = _statements(con, raw_root, table, codes, start, as_of)
            except (OSError, duckdb.Error):
                tables[table] = pd.DataFrame()
                unavailable.add(table)
    balance = tables["balancesheet"]
    if not balance.empty:
        balance["debt_ratio"] = ratio(balance, "total_liab", "total_assets")
    income = tables["income"]
    quality = prepare_ocf_to_profit(income, tables["cashflow"])
    if not quality.empty:
        # Each separate publication creates an event. Only the last one can
        # contain both selected versions when the two disclosure dates differ.
        quality = quality.sort_values("availability_date").drop_duplicates(
            ["ts_code", "end_date"], keep="last"
        )
        tables["income"] = income.merge(
            quality[["ts_code", "end_date", "ocf_to_profit"]],
            on=["ts_code", "end_date"],
            how="left",
            validate="one_to_one",
        )
    rows: dict[str, dict[str, dict[str, Any]]] = {code: {} for code in codes}
    for name, frame in tables.items():
        for record in frame.to_dict("records"):
            rows[record["ts_code"]][name] = {str(k): v for k, v in record.items()}
    return {code: _note(records, unavailable) for code, records in rows.items()}
