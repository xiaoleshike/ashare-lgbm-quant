"""Bounded raw publications. Neither report dates nor event dates prove availability."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import pandas as pd

from ashare_quant.data.exceptions import DataValidationError, TushareNoDataError
from ashare_quant.data.source_policy import require_active_datasets

if TYPE_CHECKING:
    from ashare_quant.data.tushare_client import TushareClient


@dataclass(frozen=True)
class Feed:
    date_arg: str
    columns: tuple[str, ...]
    limit: int
    fields: str = ""
    response_date: str = ""
    unique: tuple[str, ...] = ()
    code_arg: str = ""


FEEDS = {
    "stock_st": Feed(
        "trade_date",
        ("ts_code", "trade_date", "type", "type_name"),
        1000,
        unique=("ts_code", "type"),
    ),
    "st": Feed("pub_date", ("ts_code", "pub_date", "imp_date", "st_type"), 1000),
    "disclosure_date": Feed(
        "ann_date",
        ("ts_code", "ann_date", "end_date", "pre_date", "actual_date", "modify_date"),
        6000,
        fields="ts_code,ann_date,end_date,pre_date,actual_date,modify_date",
    ),
    "fina_audit": Feed(
        "range",
        ("ts_code", "ann_date", "end_date", "audit_result"),
        1000,
        response_date="ann_date",
        code_arg="ts_code",
    ),
    "index_classify": Feed(
        "",
        ("index_code", "industry_name", "parent_code", "level", "industry_code", "src"),
        1000,
        fields="index_code,industry_name,parent_code,level,industry_code,is_pub,src",
        unique=("index_code",),
    ),
    "index_member_all": Feed(
        "",
        ("ts_code", "l1_code", "l2_code", "l3_code", "in_date", "out_date", "is_new"),
        2000,
        code_arg="ts_code",
    ),
    "index_weight": Feed(
        "range",
        ("index_code", "con_code", "trade_date", "weight"),
        1000,
        response_date="trade_date",
        unique=("con_code",),
        code_arg="index_code",
    ),
    "bak_basic": Feed(
        "trade_date", ("trade_date", "ts_code", "name", "list_date"), 7000, unique=("ts_code",)
    ),
    "stk_alert": Feed(
        "trade_date",
        ("ts_code", "start_date", "end_date", "type"),
        1000,
        response_date="start_date",
    ),
    "stk_holdernumber": Feed("ann_date", ("ts_code", "ann_date", "end_date", "holder_num"), 3000),
    "stk_shock": Feed("trade_date", ("ts_code", "trade_date", "reason", "period"), 1000),
    "stk_high_shock": Feed("trade_date", ("ts_code", "trade_date", "reason", "period"), 1000),
    "stk_seasoned": Feed(
        "ann_date", ("ts_code", "ann_date", "first_ann_date", "cur_stage", "update_flag"), 3000
    ),
    "top10_floatholders": Feed(
        "period",
        (
            "ts_code",
            "end_date",
            "ann_date",
            "holder_name",
            "hold_amount",
            "hold_ratio",
            "hold_float_ratio",
        ),
        1000,
        response_date="end_date",
        code_arg="ts_code",
    ),
    "fund_portfolio": Feed(
        "period",
        ("ts_code", "end_date", "ann_date", "symbol", "mkv", "amount"),
        1000,
        response_date="end_date",
        code_arg="ts_code",
    ),
    "block_trade": Feed(
        "trade_date", ("ts_code", "trade_date", "price", "vol", "amount", "buyer", "seller"), 1000
    ),
    "report_rc": Feed(
        "report_date",
        ("ts_code", "report_date", "quarter", "org_name", "report_title", "create_time"),
        3000,
        fields=(
            "ts_code,name,report_date,report_title,report_type,classify,org_name,"
            "author_name,quarter,op_rt,op_pr,tp,np,eps,pe,rd,roe,ev_ebitda,rating,"
            "max_price,min_price,imp_dg,create_time"
        ),
    ),
}

# These identities are feed-local, not a grant to resolve security aliases.
MARKET_FEEDS = {
    "moneyflow_cnt_ths": Feed(
        "trade_date",
        ("trade_date", "ts_code", "name", "net_buy_amount", "net_sell_amount", "net_amount"),
        5000,
        unique=("ts_code",),
    ),
    "moneyflow_ind_dc": Feed(
        "trade_date",
        ("trade_date", "ts_code", "name", "content_type", "net_amount", "net_amount_rate", "rank"),
        5000,
        unique=("content_type", "ts_code"),
    ),
    "limit_step": Feed(
        "trade_date", ("trade_date", "ts_code", "name", "nums"), 2000, unique=("ts_code",)
    ),
    "sw_daily": Feed(
        "trade_date",
        ("ts_code", "trade_date", "name", "open", "high", "low", "close", "pct_change"),
        4000,
        unique=("ts_code",),
    ),
    "margin_coll": Feed(
        "trade_date",
        (
            "ts_code",
            "trade_date",
            "seq_no",
            "pre_qty",
            "change_qty",
            "qty",
            "guar_mcap",
            "total_mcap",
            "guar_ratio",
        ),
        6000,
        unique=("ts_code",),
        code_arg="ts_code",
    ),
    "bse_mapping": Feed("", ("name", "o_code", "n_code", "list_date"), 1000, unique=("o_code",)),
    "new_share": Feed(
        "range",
        ("ts_code", "sub_code", "name", "ipo_date", "issue_date"),
        2000,
        response_date="ipo_date",
        unique=("ts_code",),
    ),
    "daily_info": Feed(
        "trade_date",
        ("trade_date", "ts_code", "ts_name", "exchange", "com_count"),
        4000,
        unique=("ts_code",),
    ),
    "index_dailybasic": Feed(
        "trade_date",
        ("trade_date", "ts_code", "total_mv", "pe", "pe_ttm", "pb"),
        3000,
        unique=("ts_code",),
    ),
}
FEEDS.update(MARKET_FEEDS)
MARKET_CODES = {
    "moneyflow_cnt_ths": r"[0-9]{6}\.TI",
    "moneyflow_ind_dc": r"BK[0-9]+\.DC",
    "sw_daily": r"[0-9]{6}\.SI",
    "daily_info": r"(SH|SZ)_[A-Za-z0-9_]+",
    "index_dailybasic": r"[A-Z0-9]{6}\.(SH|SZ|CSI)",
}

KEY = ("source_date", "source_version", "source_ordinal")
META = (*KEY, "observed_at_utc", "source_query", "source_rows", "source_scope")
# Extra native inputs needed when projecting only usable dates.
QUALITY_FEEDS = {"stk_holdernumber": ("holder_num",), "report_rc": ("ts_code",), "bak_basic": ()}
QUALITY_COLUMNS = ("source_quality", "source_quarantined_rows")
MAX_PAGES = 32
MAX_DAYS = 31
SECURITY = r"[0-9]{6}\.(SH|SZ|BJ)"
FUND = r"[0-9]{6}\.(SH|SZ|OF)"


def check_scope(names: tuple[str, ...], code: str | None) -> None:
    pattern = FUND if names == ("fund_portfolio",) else SECURITY
    if code is not None and (
        len(names) != 1 or names[0] not in FEEDS or not re.fullmatch(pattern, code)
    ):
        raise DataValidationError(
            "--source-code requires one scoped dataset and an exchange-qualified code"
        )
    for name in names:
        if name in FEEDS and bool(FEEDS[name].code_arg) != (code is not None):
            raise DataValidationError(f"{name}: missing or unexpected --source-code")


def check_window(name: str, start: str, end: str) -> tuple[str, ...]:
    days = checked_days(start, end)
    if name == "limit_step" and start < "20231113":
        raise DataValidationError("limit_step: starts at 20231113")
    if FEEDS[name].date_arg == "period" and (
        start != end or end[4:] not in {"0331", "0630", "0930", "1231"}
    ):
        raise DataValidationError(f"{name}: require one explicit quarter end")
    if not FEEDS[name].date_arg and (
        start != end or start != datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    ):
        raise DataValidationError(f"{name} is a current snapshot; require today in Shanghai")
    return days


def checked_days(start: str, end: str) -> tuple[str, ...]:
    try:
        first, last = (datetime.strptime(day, "%Y%m%d") for day in (start, end))
    except ValueError as error:
        raise DataValidationError("invalid research YYYYMMDD date") from error
    if first.strftime("%Y%m%d") != start or last.strftime("%Y%m%d") != end:
        raise DataValidationError("invalid research YYYYMMDD date")
    if not 0 <= (last - first).days < MAX_DAYS:
        raise DataValidationError(f"research downloads require 1..{MAX_DAYS} calendar days")
    return tuple(pd.date_range(first, last).strftime("%Y%m%d"))


def _json(obj: object) -> str:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _encoded_rows(frame: pd.DataFrame) -> list[str]:
    # Parquet may promote integers to floats when another batch introduces nulls.
    return [
        _json({k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in row.items()})
        for row in frame.astype(object).where(frame.notna(), None).to_dict("records")
    ]


def _missing_holders(frame: pd.DataFrame) -> pd.Series:
    counts = pd.to_numeric(frame.holder_num, errors="coerce")
    valid = (counts.gt(0) & counts.mod(1).eq(0)).fillna(False)
    missing = frame.holder_num.isna()
    if (~missing & ~valid).any():
        raise DataValidationError("invalid holder_num")
    return missing


def observation_quality(name: str, frame: pd.DataFrame, calendar: Mapping[str, bool]) -> pd.Series:
    """Recompute row usability from original values, never from a stored flag."""
    result = pd.Series("OK", index=frame.index, dtype="string")
    if name == "stk_holdernumber":
        result.loc[_missing_holders(frame)] = "MISSING_HOLDER_NUM"
    elif name == "report_rc":
        valid = frame.ts_code.astype("string").str.fullmatch(SECURITY, na=False)
        result.loc[~valid] = "INVALID_SECURITY_IDENTITY"
    elif name == "bak_basic":
        flags = frame.source_date.map(calendar)
        if flags.isna().any():
            raise DataValidationError("bak_basic: missing trade_cal coverage")
        result.loc[flags.eq(False)] = "NON_TRADING_DAY"
    if "source_quality" in frame:
        # Old partitions may have no flags; never trust them to allow a row.
        stored = frame.source_quality
        if (stored.notna() & ~result.eq(stored)).any():
            raise DataValidationError(f"{name}: source_quality disagrees with raw evidence")
    return result


@dataclass
class ObservationAudit:
    rows: int = 0
    reasons: Counter[str] = field(default_factory=Counter)
    days: set[str] = field(default_factory=set)

    def record(self, frame: pd.DataFrame, quality: pd.Series) -> None:
        self.rows += len(frame)
        rejected = quality.ne("OK")
        self.reasons.update(quality.loc[rejected])
        self.days.update(frame.loc[rejected, "source_date"])

    def summary(self) -> str:
        sample = ",".join(sorted(self.days)[:10])
        return (
            f"usable_rows={self.rows - self.reasons.total()} "
            f"quarantined_rows={self.reasons.total()} affected_dates={len(self.days)} "
            f"first_dates={sample} reasons={dict(sorted(self.reasons.items()))}"
        )


def _market_dates(values: pd.Series) -> pd.Series:
    text = values.astype("string")
    valid = text.str.fullmatch(r"[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2}", na=False)
    return pd.to_datetime(
        text.where(valid).str.replace("-", "", regex=False), format="%Y%m%d", errors="coerce"
    )


def _check_mapping_day(day: str, observed: datetime) -> None:
    if observed.astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d") != day:
        raise DataValidationError("bse_mapping: observation outside snapshot date")


def _market_checks(name: str, frame: pd.DataFrame) -> None:
    if name == "bse_mapping":
        for column in ("o_code", "n_code"):
            if not frame[column].astype("string").str.fullmatch(r"[0-9]{6}\.BJ", na=False).all():
                raise DataValidationError("bse_mapping: invalid Beijing code")
        dates = _market_dates(frame.list_date)
        if dates.isna().any() or frame.o_code.eq(frame.n_code).any():
            raise DataValidationError("bse_mapping: invalid listing date or identical codes")
    elif name == "new_share":
        issue = _market_dates(frame.issue_date)
        ipo = _market_dates(frame.ipo_date)
        if (frame.issue_date.notna() & (issue.isna() | issue.lt(ipo))).any():
            raise DataValidationError("new_share: invalid listing date")
    elif name == "daily_info":
        if not frame.ts_code.astype("string").str[:2].eq(frame.exchange).fillna(False).all():
            raise DataValidationError("daily_info: unexpected exchange")
    elif name == "sw_daily":
        close = pd.to_numeric(frame.close, errors="coerce")
        if not close.between(0, float("inf"), inclusive="neither").fillna(False).all():
            raise DataValidationError("sw_daily: invalid close")
    elif name == "margin_coll":
        for field in ("qty", "pre_qty", "guar_mcap", "total_mcap"):
            values = pd.to_numeric(frame[field], errors="coerce")
            if not values.between(0, float("inf"), inclusive="left").fillna(False).all():
                raise DataValidationError(f"margin_coll: invalid {field}")
    elif name in {"moneyflow_cnt_ths", "moneyflow_ind_dc"}:
        amounts = pd.to_numeric(frame.net_amount, errors="coerce")
        if not amounts.abs().lt(float("inf")).fillna(False).all():
            raise DataValidationError(f"{name}: invalid net amount")
        if (
            name == "moneyflow_ind_dc"
            and not frame.content_type.isin(["行业", "概念", "地域"]).all()
        ):
            raise DataValidationError("moneyflow_ind_dc: invalid board type")
    elif name == "limit_step":
        if not frame.nums.astype("string").str.fullmatch(r"[1-9][0-9]*", na=False).all():
            raise DataValidationError("limit_step: invalid streak")


def _check(name: str, day: str, frame: pd.DataFrame, params: dict[str, str]) -> None:
    feed = FEEDS[name]
    if not frame.columns.is_unique or set(frame.columns).intersection(META + QUALITY_COLUMNS):
        raise DataValidationError(f"{name}: duplicate or reserved columns")
    if not set(feed.columns).issubset(frame):
        raise DataValidationError(f"{name}: unexpected schema or unverified empty response")
    if frame.empty:
        return
    date = feed.response_date or feed.date_arg
    if (
        date
        and not frame[date].astype("string").isin([day, f"{day[:4]}-{day[4:6]}-{day[6:]}"]).all()
    ):
        raise DataValidationError(f"{name}: unexpected {date} for {day}")
    for key in ("ts_code", "index_code", "src", "level", "is_new"):
        if key in params and not frame[key].eq(params[key]).fillna(False).all():
            raise DataValidationError(f"{name}: wrong {key}")
    for code in ("ts_code", "con_code"):
        pattern = FUND if name == "fund_portfolio" else SECURITY
        if code == "ts_code":
            pattern = MARKET_CODES.get(name, pattern)
        if name == "report_rc" and code == "ts_code":
            # Preserve unverified alphanumeric codes, never map them to securities.
            # Wrong markets and broken response shapes still abort the whole slice.
            pattern = r"[A-Z0-9]{6}\.(SH|SZ|BJ)"
        if (
            code in frame
            and not frame[code].astype("string").str.fullmatch(pattern, na=False).all()
        ):
            raise DataValidationError(f"{name}: invalid security identity")
    if (
        name == "fund_portfolio"
        and not frame.symbol.astype("string")
        .str.fullmatch(rf"{SECURITY}|[0-9]{{4,5}}\.HK", na=False)
        .all()
    ):
        raise DataValidationError("invalid fund holding identity")
    if name in MARKET_FEEDS:
        _market_checks(name, frame)
    if name == "block_trade":
        for col in ("price", "vol", "amount"):
            values = pd.to_numeric(frame[col], errors="coerce")
            if not values.between(0, float("inf"), inclusive="neither").fillna(False).all():
                raise DataValidationError(f"block_trade: invalid {col}")
    if name == "index_member_all":
        start = pd.to_datetime(frame.in_date, format="%Y%m%d", errors="coerce")
        end = pd.to_datetime(frame.out_date, format="%Y%m%d", errors="coerce")
        if start.isna().any() or (frame.out_date.notna() & (end.isna() | end.lt(start))).any():
            raise DataValidationError("invalid industry membership interval")
    if name == "stk_holdernumber":
        _missing_holders(frame)
    for col in feed.unique:
        if not frame[col].astype("string").str.fullmatch(r"\S+", na=False).all():
            raise DataValidationError(f"{name}: invalid {col}")


def _page_set(
    client: TushareClient, name: str, day: str, params: dict[str, str], page_size: int
) -> pd.DataFrame:
    feed = FEEDS[name]
    size = min(feed.limit, page_size)
    pages: list[pd.DataFrame] = []
    seen: set[str] = set()
    promised = False
    for page in range(MAX_PAGES):
        try:
            frame = client.query(name, **params, limit=size, offset=page * size)
        except TushareNoDataError:
            if promised:
                raise DataValidationError(f"{name}: missing promised page on {day}") from None
            break
        if len(frame) > size:
            raise DataValidationError(f"{name}: oversized page on {day}")
        _check(name, day, frame, params)
        more = frame.attrs.get("has_more")
        if promised and frame.empty:
            raise DataValidationError(f"{name}: missing promised page on {day}")
        if more and len(frame) < size:
            raise DataValidationError(f"{name}: truncated page on {day}")
        if frame.empty:
            break
        if pages and set(frame.columns) != set(pages[0].columns):
            raise DataValidationError(f"{name}: schema changed between pages")
        # Same-page identical trades are observations, not duplicates to discard.
        # At page boundaries repetition is indistinguishable from a bad offset.
        rows = set(_encoded_rows(frame))
        if seen.intersection(rows):
            raise DataValidationError(f"{name}: overlapping pages on {day}")
        seen.update(rows)
        pages.append(frame)
        promised = more is True
        if len(frame) < size or more is False:
            break
    else:
        raise DataValidationError(f"{name}: page budget exceeded")
    if not pages:
        return pd.DataFrame()
    result = pd.concat(pages, ignore_index=True)
    if name == "bse_mapping" and result.n_code.duplicated().any():
        raise DataValidationError("bse_mapping: duplicate target code")
    if feed.unique and result.duplicated(list(feed.unique)).any():
        raise DataValidationError(f"{name}: conflicting or duplicate key on {day}")
    if name == "index_weight":
        weights = pd.to_numeric(result.weight, errors="coerce")
        if (
            not weights.gt(0).fillna(False).all()
            or abs(weights.sum() - 100) > 1
            or (params["index_code"] in {"000300.SH", "399300.SZ"} and len(result) != 300)
        ):
            raise DataValidationError("incomplete index_weight composition or invalid weights")
    return result


def _requests(name: str, day: str, code: str | None) -> list[dict[str, str]]:
    feed = FEEDS[name]
    if name == "index_classify":
        return [
            dict(src=src, level=level, fields=feed.fields)
            for src in ("SW2014", "SW2021")
            for level in ("L1", "L2", "L3")
        ]
    if name == "index_member_all" and code:
        return [dict(ts_code=code, is_new=flag) for flag in ("Y", "N")]
    if not feed.date_arg:
        return [{}]
    params = (
        {"start_date": day, "end_date": day} if feed.date_arg == "range" else {feed.date_arg: day}
    )
    if code:
        params[feed.code_arg] = code
    if feed.fields:
        params["fields"] = feed.fields
    return [params]


def fetch_observations(
    client: TushareClient,
    name: str,
    day: str,
    page_size: int,
    code: str | None = None,
    *,
    calendar: Mapping[str, bool] | None = None,
) -> pd.DataFrame:
    """One logical response version, including duplicate multiplicity, independent of page order."""
    require_active_datasets((name,))
    check_scope((name,), code)
    check_window(name, day, day)
    queries = _requests(name, day, code)
    pages = [_page_set(client, name, day, p, page_size) for p in queries]
    if name == "index_classify":
        for i, part in enumerate(pages):
            if (
                part.empty
                or part.industry_code.isna().any()
                or part.industry_code.duplicated().any()
            ):
                raise DataValidationError("missing or ambiguous industry dictionary")
            if i % 3 and not part.parent_code.isin(pages[i - 1].industry_code).all():
                raise DataValidationError("industry parent not found in same version")
    data = pd.concat(pages, ignore_index=True) if len(pages) > 1 else pages[0]
    if data.empty:
        return data
    query = _json(
        {"endpoint": name, "params": queries, "day": day, "columns": sorted(data.columns)}
    )
    rows = _encoded_rows(data)
    order = sorted(range(len(rows)), key=rows.__getitem__)
    digest = hashlib.sha256(query.encode())
    for i in order:
        digest.update(b"\n" + rows[i].encode())
    observed_at = datetime.now(UTC)
    if name == "bse_mapping":
        _check_mapping_day(day, observed_at)
    observed = (
        data.iloc[order]
        .reset_index(drop=True)
        .assign(
            source_date=day,
            source_version=digest.hexdigest(),
            source_ordinal=range(len(data)),
            source_rows=len(data),
            source_query=query,
            source_scope=code or "ALL",
            observed_at_utc=observed_at.isoformat(),
        )
    )
    if name in QUALITY_FEEDS:
        observed["source_quality"] = observation_quality(name, observed, calendar or {})
    return observed


def verify_observations(
    name: str, frames: Iterator[pd.DataFrame], *, calendar: Mapping[str, bool] | None = None
) -> ObservationAudit:
    """Recheck version runs in physical primary-key order, across scanner batch splits."""
    last: tuple[str, str] | None = None
    audit = ObservationAudit()
    ordinal = expected = 0
    digest = hashlib.sha256()
    metadata: tuple[str | int, ...] = ()
    columns: list[str] = []
    market_keys: set[tuple[object, ...]] = set()
    targets: set[str] = set()
    try:
        for frame in frames:
            if (
                not set((*META, *FEEDS[name].columns)).issubset(frame)
                or frame[list(META)].isna().any().any()
            ):
                raise DataValidationError("missing observation fields")
            if name in QUALITY_FEEDS:
                audit.record(frame, observation_quality(name, frame, calendar or {}))
            else:
                audit.rows += len(frame)
            for (day, version), part in frame.groupby(
                ["source_date", "source_version"], sort=False
            ):
                if not isinstance(day, str) or not isinstance(version, str):
                    raise DataValidationError("non-string observation identity")
                first = part.iloc[0]
                if last != (day, version):
                    if last is not None and (
                        last >= (day, version)
                        or ordinal != expected
                        or digest.hexdigest() != last[1]
                    ):
                        raise DataValidationError("incomplete or altered observation version")
                    checked_days(day, day)
                    code = None if first.source_scope == "ALL" else first.source_scope
                    check_scope((name,), code)
                    observed_at = datetime.fromisoformat(first.observed_at_utc)
                    if observed_at.tzinfo is None:
                        raise DataValidationError("observation timestamp has no timezone")
                    if name == "bse_mapping":
                        _check_mapping_day(day, observed_at)
                    columns = json.loads(first.source_query)["columns"]
                    if (
                        not isinstance(columns, list)
                        or columns != sorted(set(columns))
                        or not set(FEEDS[name].columns).issubset(columns)
                        or set(columns).intersection(META + QUALITY_COLUMNS)
                        or first.source_query
                        != _json(
                            {
                                "endpoint": name,
                                "params": _requests(name, day, code),
                                "day": day,
                                "columns": columns,
                            }
                        )
                    ):
                        raise DataValidationError("invalid observation query")
                    last = (day, version)
                    market_keys.clear()
                    targets.clear()
                    metadata = tuple(first[k] for k in META[3:])
                    digest = hashlib.sha256(first.source_query.encode())
                    ordinal = 0
                    expected = int(first.source_rows)
                    if expected != first.source_rows or expected < 1:
                        raise DataValidationError("invalid observation row count")
                if part.source_ordinal.tolist() != list(
                    range(ordinal, ordinal + len(part))
                ) or not all(part[k].eq(v).all() for k, v in zip(META[3:], metadata, strict=True)):
                    raise DataValidationError("mixed observation metadata or invalid ordinal")
                extra = part.columns.difference([*columns, *META])
                if name in MARKET_FEEDS:
                    scope = None if first.source_scope == "ALL" else first.source_scope
                    _check(name, day, part[columns], _requests(name, day, scope)[0])
                    old_size = len(market_keys)
                    market_keys.update(
                        part[list(FEEDS[name].unique)].itertuples(index=False, name=None)
                    )
                    if len(market_keys) != old_size + len(part):
                        raise DataValidationError(f"{name}: duplicate observation key")
                    if name == "bse_mapping":
                        targets.update(part.n_code)
                        if len(targets) != len(market_keys):
                            raise DataValidationError("bse_mapping: duplicate target code")
                if name in QUALITY_FEEDS:
                    extra = extra.drop("source_quality", errors="ignore")
                    _check(name, day, part[columns], {})
                if len(extra) and part[extra].notna().any().any():
                    raise DataValidationError("unexpected values outside observation schema")
                for row in _encoded_rows(part[columns]):
                    digest.update(b"\n" + row.encode())
                ordinal += len(part)
    except (KeyError, ValueError, TypeError, OverflowError) as error:
        raise DataValidationError(f"{name}: malformed observation") from error
    if last and (ordinal != expected or digest.hexdigest() != last[1]):
        raise DataValidationError("incomplete or altered observation version")
    return audit
