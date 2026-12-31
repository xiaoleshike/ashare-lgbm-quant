"""Historical and incremental Tushare ingestion orchestration."""

from __future__ import annotations

import logging
from calendar import monthrange
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from ashare_quant.config import AppSettings
from ashare_quant.data import paged_observations as paged
from ashare_quant.data import research_feeds
from ashare_quant.data.board_feeds import (
    check_ths_directory,
    fetch_board_day,
    fetch_ths_members,
    validate_ths_day,
)
from ashare_quant.data.datasets import ALL_DATASETS, DEFAULT_DATASETS, DatasetSpec, get_dataset_spec
from ashare_quant.data.exceptions import (
    DataValidationError,
    TushareNoDataError,
    TusharePermissionError,
    TushareRequestError,
)
from ashare_quant.data.share_float_observations import capture_observations, merge_observations
from ashare_quant.data.source_policy import require_active_datasets
from ashare_quant.data.storage import DatasetStatus, ParquetDataStore
from ashare_quant.data.ths_quarantine import quarantine_members
from ashare_quant.data.tushare_client import TushareApiFactory, TushareClient, TushareClientConfig

LOGGER = logging.getLogger(__name__)
MAX_ANNOUNCEMENT_PAGES = 100
MARGIN_CODE_SUFFIX = {"SSE": ".SH", "SZSE": ".SZ", "BSE": ".BJ"}
# BSE's margin business launch (not the exchange opening date): bse.cn/important_news/200015060.html
BSE_MARGIN_START = "20230213"
type DataFrame = pd.DataFrame


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """Outcome for one dataset download operation."""

    dataset: str
    rows_written: int = 0
    skipped: bool = False
    message: str = ""
    refresh_failed: bool = False
    provider_latest: str | None = None
    pending_dates: tuple[str, ...] = ()


@dataclass
class _PublicationWindow:
    """Observations in this request window, not a promise of provider completeness."""

    prior: str
    observed: set[str] = field(default_factory=set)
    missing_exchanges: dict[str, list[str]] = field(default_factory=dict)

    def observe(self, spec: DatasetSpec, frame: DataFrame) -> None:
        if not frame.empty and spec.date_column:
            self.observed.update(frame[spec.date_column].dropna().astype(str).unique())

    def result(self, name: str, rows: int, targets: tuple[str, ...]) -> DownloadResult:
        latest = max(self.observed, default=None)
        watermark = max(self.prior, latest or "")
        pending = tuple(d for d in targets if d > watermark)
        holes = [d for d in targets if self.prior < d <= watermark and d not in self.observed]
        message = f"provider_latest={latest or 'UNVERIFIED'} prior_local={self.prior}"
        if pending:
            message += f" PENDING_PUBLICATION={pending[0]}..{pending[-1]} ({len(pending)})"
        if self.missing_exchanges:
            message += f" missing_exchanges={self.missing_exchanges}"
        if holes:
            message += f" INTERNAL_GAP={holes[:5]} ({len(holes)})"
        return DownloadResult(
            name,
            rows,
            message=message,
            provider_latest=latest,
            pending_dates=pending,
            refresh_failed=bool(holes),
        )


@dataclass(frozen=True, slots=True)
class GapReport:
    """Missing trading-date coverage for one dataset."""

    dataset: str
    start_date: str
    end_date: str
    expected_dates: int
    missing_dates: tuple[str, ...] = ()
    missing_by_entity: dict[str, tuple[str, ...]] = field(default_factory=dict)
    excluded_before_inception_by_entity: dict[str, tuple[str, ...]] = field(default_factory=dict)
    skipped: bool = False
    message: str = ""

    @property
    def has_gaps(self) -> bool:
        """Return whether this report contains missing expected coverage."""

        return bool(self.missing_dates or self.missing_by_entity)

    @property
    def excluded_before_inception(self) -> int:
        """Return expected entity-date pairs excluded before configured inception."""

        return sum(len(dates) for dates in self.excluded_before_inception_by_entity.values())


class DataIngestionService:
    """Coordinate Tushare downloads, local storage, and resumable updates."""

    def __init__(
        self,
        settings: AppSettings,
        store: ParquetDataStore | None = None,
        client: TushareClient | None = None,
        *,
        api_factory: TushareApiFactory | None = None,
    ) -> None:
        if client is not None and api_factory is not None:
            raise ValueError("cannot provide both client and API factory")
        self._settings = settings
        self._store = store or build_store(None, settings)
        self._client = client
        self._research_client = client
        self._observation_client = client
        self._api_factory = api_factory

    @property
    def store(self) -> ParquetDataStore:
        """Return the configured local data store."""

        return self._store

    def init(
        self,
        dataset_names: tuple[str, ...] = DEFAULT_DATASETS,
        start_date: str | None = None,
        end_date: str | None = None,
        *,
        source_code: str | None = None,
    ) -> list[DownloadResult]:
        """Run full historical initialization for selected datasets."""

        require_active_datasets(dataset_names)
        if any(get_dataset_spec(name).requires_bounded_init for name in dataset_names):
            if not start_date or not end_date:
                raise DataValidationError(
                    "bounded dataset init requires explicit start and end dates"
                )
            for day in (start_date, end_date):
                try:
                    if datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day:
                        raise ValueError(day)
                except ValueError as error:
                    raise DataValidationError(f"invalid YYYYMMDD bound: {day}") from error
            if start_date > end_date:
                raise DataValidationError("start date exceeds end date")
        start = start_date or self._settings.data.default_start_date
        end = end_date or today_yyyymmdd()
        if dataset_names != ALL_DATASETS or source_code is not None:
            research_feeds.check_scope(dataset_names, source_code)
            for research_name in set(dataset_names).intersection(research_feeds.FEEDS):
                research_feeds.check_window(research_name, start, end)
        results: list[DownloadResult] = []
        for name in self._with_calendar_first(dataset_names):
            if name == "concept_detail" and self._directory_failed(results):
                results.append(self._blocked_members(end))
            elif name not in research_feeds.FEEDS:
                results.append(self._download_dataset(get_dataset_spec(name), start, end))
            elif dataset_names == ALL_DATASETS:
                results.append(
                    DownloadResult(name, skipped=True, message="requires explicit research dataset")
                )
            else:
                results.append(self._download_research(name, start, end, source_code))
        return results

    def update(
        self,
        dataset_names: tuple[str, ...] = DEFAULT_DATASETS,
        end_date: str | None = None,
        refresh_snapshots: bool = False,
        repair_gaps: bool = False,
        *,
        source_code: str | None = None,
    ) -> list[DownloadResult]:
        """Run incremental update from local coverage where possible."""

        require_active_datasets(dataset_names)
        end = end_date or today_yyyymmdd()
        if dataset_names != ALL_DATASETS or source_code is not None:
            research_feeds.check_scope(dataset_names, source_code)
            for research_name in set(dataset_names).intersection(research_feeds.FEEDS):
                if not end_date and research_feeds.FEEDS[research_name].date_arg == "period":
                    raise DataValidationError("quarterly updates require an explicit --end-date")
                research_feeds.check_window(research_name, end, end)
        # Preflight before adding calendar dependencies; never implicitly seed these endpoints.
        seeds = {
            name: self._store.status(spec)
            for name in dataset_names
            if (spec := get_dataset_spec(name)).requires_bounded_init
            and spec.fetch_mode != "paged_events"
            and name not in research_feeds.FEEDS
        }
        unseeded = {name for name, seed in seeds.items() if seed.max_date is None}
        results = [
            DownloadResult(
                name, skipped=True, message="requires init with explicit start and end dates"
            )
            for name in seeds
            if name in unseeded
        ]
        active = tuple(name for name in dataset_names if name not in unseeded)
        for name in self._with_calendar_first(active):
            spec = get_dataset_spec(name)
            if name == "concept_detail" and self._directory_failed(results):
                results.append(self._blocked_members(end))
                continue
            if name in research_feeds.FEEDS:
                if dataset_names == ALL_DATASETS:
                    results.append(
                        DownloadResult(
                            name, skipped=True, message="requires explicit research dataset"
                        )
                    )
                else:
                    results.append(self._update_research(spec, end, source_code))
                continue
            if spec.fetch_mode == "board_day":
                results.extend(self._update_board(spec, seeds[name], end, repair_gaps))
                continue
            if spec.fetch_mode == "paged_events":
                results.append(self._update_events(spec, end))
                continue
            if spec.fetch_mode == "paged_options":
                if self._store.status(spec).exists and self._should_skip_snapshot_refresh(
                    spec, refresh_snapshots
                ):
                    results.append(
                        DownloadResult(name, skipped=True, message="snapshot already exists")
                    )
                else:
                    results.append(self._download_dataset(spec, end, end))
                continue
            if repair_gaps and spec.fetch_mode not in {"trade_date", "index_codes"}:
                results.extend(
                    self.repair_gaps((name,), self._settings.data.default_start_date, end)
                )
            if spec.partitioning == "snapshot" and self._store.status(spec).exists:
                if self._should_skip_snapshot_refresh(spec, refresh_snapshots):
                    results.append(
                        DownloadResult(spec.name, skipped=True, message="snapshot already exists")
                    )
                    continue
                results.append(
                    self._refresh_snapshot(spec, self._settings.data.default_start_date, end)
                )
                continue
            if spec.date_column is None and self._store.status(spec).exists:
                results.append(
                    DownloadResult(spec.name, skipped=True, message="snapshot already exists")
                )
                continue

            max_date = seeds[name].max_date if name in seeds else self._store.max_date(spec)
            start = self._incremental_start_date(spec, max_date, end)
            if repair_gaps and spec.fetch_mode in {"trade_date", "index_codes"}:
                # The incremental query owns its entire tail. Do not first "repair"
                # an unpublished day or advance the watermark behind its back.
                before = (datetime.strptime(start, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
                if max_date and before >= self._settings.data.default_start_date:
                    results.extend(
                        self.repair_gaps(
                            (name,), self._settings.data.default_start_date, min(end, before)
                        )
                    )
            if start > end:
                results.append(
                    DownloadResult(spec.name, skipped=True, message="already up to date")
                )
                continue
            if max_date and spec.date_column:
                results.append(
                    self._download_dataset(spec, start, end, _PublicationWindow(max_date))
                )
            else:
                results.append(self._download_dataset(spec, start, end))
        return results

    def _update_board(
        self, spec: DatasetSpec, seed: DatasetStatus, end: str, repair: bool
    ) -> list[DownloadResult]:
        """Keep weekly repairs inside the seed and disjoint from the revision window."""

        if not seed.min_date or not seed.max_date:
            raise DataValidationError(f"{spec.name} invalid seed dates")
        if end < seed.min_date:
            return [DownloadResult(spec.name, skipped=True, message="before seed")]
        days = self.board_sessions(spec, seed.min_date, end)
        prior = [day for day in days if day <= seed.max_date]
        if (
            not prior
            or prior[0] != seed.min_date
            or (seed.max_date <= end and prior[-1] != seed.max_date)
        ):
            raise DataValidationError(f"{spec.name} seed not covered by trade_cal")
        index = max(0, len(prior) - spec.revision_lookback_open_days)
        results = []
        if repair and index:
            results.extend(self.repair_gaps((spec.name,), seed.min_date, prior[index - 1]))
        results.append(
            self._download_dataset(spec, prior[index], end, _PublicationWindow(seed.max_date))
        )
        return results

    def scan_gaps(
        self,
        dataset_names: tuple[str, ...] = DEFAULT_DATASETS,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[GapReport]:
        """Report missing expected trading dates without downloading data."""

        end = end_date or today_yyyymmdd()
        return [
            self._scan_dataset_gaps(get_dataset_spec(name), start_date, end)
            for name in dataset_names
        ]

    def repair_gaps(
        self,
        dataset_names: tuple[str, ...] = DEFAULT_DATASETS,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[DownloadResult]:
        """Download only missing trading dates detected from trade_cal coverage."""

        require_active_datasets(dataset_names)
        end = end_date or today_yyyymmdd()
        results: list[DownloadResult] = []
        for name in dataset_names:
            spec = get_dataset_spec(name)
            report = self._scan_dataset_gaps(spec, start_date, end, bootstrap_calendar=True)
            if report.skipped:
                results.append(DownloadResult(spec.name, skipped=True, message=report.message))
                continue
            if not report.has_gaps:
                results.append(DownloadResult(spec.name, skipped=True, message="no gaps detected"))
                continue
            rows_written = self._repair_dataset_gaps(spec, report)
            message = f"attempted gaps={len(report.missing_dates)}"
            if spec.fetch_mode == "board_day":
                remaining = self._scan_dataset_gaps(spec, report.start_date, end).missing_dates
                repaired = len(report.missing_dates) - len(remaining)
                message = f"repaired gaps={repaired} remaining={len(remaining)}"
            results.append(
                DownloadResult(
                    spec.name,
                    rows_written=rows_written,
                    message=message,
                )
            )
        return results

    def _incremental_start_date(
        self, spec: DatasetSpec, max_date: str | None, end_date: str
    ) -> str:
        if max_date is None:
            return self._settings.data.default_start_date
        if spec.fetch_mode == "finance_period_vip":
            end = datetime.strptime(end_date, "%Y%m%d")
            lookback = end - timedelta(days=self._settings.data.finance_revision_lookback_days)
            return max(
                self._settings.data.default_start_date,
                lookback.strftime("%Y%m%d"),
            )
        if spec.fetch_mode == "month":
            return next_month_start_yyyymmdd(max_date)
        if spec.fetch_mode in {"publication_date_range", "publication_month"}:
            # Re-read the last observed month and its predecessor for delayed/revised releases.
            prior_month = pd.Period(max_date[:6], freq="M") - 1
            return max(self._settings.data.default_start_date, prior_month.strftime("%Y%m01"))
        if spec.revision_lookback_open_days <= 0:
            return next_yyyymmdd(max_date)
        lookback_dates = [
            date
            for date in self._open_dates(self._settings.data.default_start_date, end_date)
            if date <= max_date
        ]
        if not lookback_dates:
            return next_yyyymmdd(max_date)
        offset = min(spec.revision_lookback_open_days, len(lookback_dates))
        return lookback_dates[-offset]

    def _update_research(self, spec: DatasetSpec, end: str, code: str | None) -> DownloadResult:
        name = spec.name
        research_feeds.checked_days(end, end)
        first, last = self._store.observation_dates(spec, code or "ALL")
        if first is None or last is None:
            return DownloadResult(name, skipped=True, message="requires init for this scope")
        if end < first:
            return DownloadResult(name, skipped=True, message="before seed")
        prior = datetime.strptime(min(last, end), "%Y%m%d") - timedelta(days=2)
        start = (
            end
            if research_feeds.FEEDS[name].date_arg in {"", "period"}
            else max(first, prior.strftime("%Y%m%d"))
        )
        if name == "new_share":
            # The query key is the subscription date. A listing date may arrive
            # weeks later, even after newer IPOs advanced the watermark.
            window = datetime.strptime(end, "%Y%m%d") - timedelta(days=research_feeds.MAX_DAYS - 1)
            start = max(first, min(last, window.strftime("%Y%m%d")))
        return self._download_research(name, start, end, code)

    def _download_research(
        self, name: str, start: str, end: str, code: str | None
    ) -> DownloadResult:
        empty = written = 0
        spec = get_dataset_spec(name)
        days = research_feeds.check_window(name, start, end)
        calendar = self._store.observation_calendar(spec, start, end)
        if name == "bak_basic" and set(days).difference(calendar):
            raise DataValidationError(f"{name}: incomplete trade_cal for {start}..{end}")
        audit = research_feeds.ObservationAudit()
        latest = None
        try:
            for day in days:
                frame = research_feeds.fetch_observations(
                    self._get_research_client(),
                    name,
                    day,
                    self._settings.data.tushare_page_size,
                    code,
                    calendar=calendar,
                )
                empty += int(frame.empty)
                if not frame.empty:
                    latest = max(day, latest or "")
                written += self._store.write(spec, frame)
                if not frame.empty and name in research_feeds.QUALITY_FEEDS:
                    audit.record(frame, frame.source_quality)
        except TusharePermissionError as error:
            return DownloadResult(name, written, skipped=True, message=str(error))
        return DownloadResult(
            name,
            written,
            skipped=not written,
            message=f"empty_queries={empty}; raw observations only"
            + f"; latest_nonempty_request={latest or 'UNVERIFIED'}"
            + (f"; {audit.summary()}" if audit.days else ""),
        )

    def _update_events(self, spec: DatasetSpec, end: str) -> DownloadResult:
        research_feeds.checked_days(end, end)
        by_month = self._store.observation_partitions(spec)
        if not by_month:
            return DownloadResult(spec.name, skipped=True, message="requires bounded event init")
        # Latest requested day can have zero events. Legacy maxima only bound the
        # transition window; they never certify earlier query coverage.
        if not spec.date_column:
            raise DataValidationError(f"{spec.name}: missing event date column")
        latest = paged.read_partition(spec, by_month[max(by_month)])
        dates = set(latest[spec.date_column]).union(paged.verified_days(spec, latest))
        if not dates:
            raise DataValidationError(f"{spec.name}: no dated seed")
        last = max(dates)
        if last > end:
            return DownloadResult(spec.name, skipped=True, message="before stored event watermark")
        prior = (datetime.strptime(last, "%Y%m%d") - timedelta(days=6)).strftime("%Y%m%d")
        # The first day of a short seed can be in the previous partition.
        first_month = min(by_month)
        if first_month != max(by_month) and first_month == prior[:6]:
            first = paged.read_partition(spec, by_month[first_month])
            dates.update(first[spec.date_column])
            dates.update(paged.verified_days(spec, first))
        start = max(min(dates), prior) if first_month >= prior[:6] else prior
        if (
            datetime.strptime(end, "%Y%m%d") - datetime.strptime(start, "%Y%m%d")
        ).days >= research_feeds.MAX_DAYS:
            raise DataValidationError(
                f"{spec.name}: stale event watermark; use bounded init {start}..{end}"
            )
        return self._download_dataset(spec, start, end)

    def _download_observations(self, spec: DatasetSpec, start: str, end: str) -> DownloadResult:
        self._store.observation_partitions(spec)
        if self._observation_client is None:
            from ashare_quant.data.research_transport import ObservationTransport

            self._observation_client = self._make_client(self._api_factory or ObservationTransport)
        size = self._settings.data.tushare_page_size
        written = queries = empty = 0
        latest = None
        try:
            if spec.fetch_mode == "paged_options":
                batch = paged.fetch(self._observation_client, spec, size)
                written = self._store.replace_snapshot(spec, batch)
                queries = len(paged.EXCHANGES)
            else:
                for month in iter_months(start, end):
                    month_end = f"{month}{monthrange(int(month[:4]), int(month[4:]))[1]:02d}"
                    days = research_feeds.checked_days(
                        max(start, month + "01"), min(end, month_end)
                    )
                    frames = [paged.fetch(self._observation_client, spec, size, d) for d in days]
                    written += self._store.write_event_month(spec, month, frames)
                    queries += len(days)
                    empty += sum(f.empty for f in frames)
                    for day, frame in zip(days, frames, strict=True):
                        if not frame.empty:
                            latest = day
        except TusharePermissionError as error:
            return DownloadResult(
                spec.name, written, skipped=True, message=str(error), refresh_failed=True
            )
        return DownloadResult(
            spec.name,
            written,
            message=f"verified_queries={queries}; empty_queries={empty}; raw observations only",
            provider_latest=latest,
        )

    def _download_dataset(
        self,
        spec: DatasetSpec,
        start_date: str,
        end_date: str,
        publication: _PublicationWindow | None = None,
    ) -> DownloadResult:
        rows_written = 0
        if spec.fetch_mode in {"paged_events", "paged_options"}:
            return self._download_observations(spec, start_date, end_date)
        try:
            if spec.name in {"concept", "concept_detail"}:
                return self._refresh_snapshot(spec, start_date, end_date)
            if spec.fetch_mode == "finance_period_vip":
                rows_written = self._download_finance(spec, start_date, end_date, publication)
            elif spec.fetch_mode == "ts_code_date_range":
                rows_written = self._download_batched(spec, start_date, end_date, publication)
            else:
                for frame in self._iter_fetch_frames(spec, start_date, end_date, publication):
                    if publication:
                        publication.observe(spec, frame)
                    rows_written += self._store.write(spec, frame)
            LOGGER.info(
                "dataset stored",
                extra={
                    "dataset": spec.name,
                    "rows_written": rows_written,
                    "start": start_date,
                    "end": end_date,
                },
            )
            if publication:
                return self._publication_result(
                    spec, publication, start_date, end_date, rows_written
                )
            return DownloadResult(spec.name, rows_written=rows_written)
        except TusharePermissionError as error:
            LOGGER.warning("dataset skipped for permission error", extra={"dataset": spec.name})
            return DownloadResult(
                spec.name,
                rows_written,
                skipped=True,
                message=str(error),
                refresh_failed=spec.name in {"concept", "concept_detail"},
            )

    def _publication_result(
        self, spec: DatasetSpec, window: _PublicationWindow, start: str, end: str, rows: int
    ) -> DownloadResult:
        targets: tuple[str, ...] = ()
        if spec.fetch_mode in {"publication_month", "month"}:
            targets = tuple(iter_months(start, end))
        elif spec.fetch_mode == "publication_date_range":
            # A sparse disclosure series has no daily continuity guarantee.
            targets = self._open_dates(start, end, bootstrap=False)[-1:]
        elif spec.date_column == "trade_date" and not spec.allow_empty_trading_days:
            targets = self._open_dates(start, end, bootstrap=False)
            if (
                spec.fetch_mode == "trade_date"
                and not window.observed
                and window.prior < start
                and targets
            ):
                # With no revision overlap, verify the last stored session upstream
                # without overwriting its data or calling it a new publication.
                window.observe(spec, self._trade_day(spec, window.prior, updating=True))
        return window.result(spec.name, rows, targets)

    def _scan_dataset_gaps(
        self,
        spec: DatasetSpec,
        start_date: str | None,
        end_date: str,
        *,
        bootstrap_calendar: bool = False,
    ) -> GapReport:
        if spec.fetch_mode == "board_day" and (start_date is None or bootstrap_calendar):
            first = self._store.status(spec).min_date
            if first is None:
                return GapReport(
                    spec.name,
                    start_date or end_date,
                    end_date,
                    0,
                    skipped=True,
                    message="requires bounded init",
                )
            start_date = max(first, start_date or first)
        start_date = start_date or self._settings.data.default_start_date
        if spec.fetch_mode == "paged_events" and not bootstrap_calendar:
            for day in (start_date, end_date):
                research_feeds.checked_days(day, day)
            if start_date > end_date:
                raise DataValidationError("invalid event gap range")
            expected = tuple(pd.date_range(start_date, end_date).strftime("%Y%m%d"))
            observed: set[str] = set()
            for path in self._store._dataset_files_for_range(spec, start_date, end_date):
                observed.update(paged.verified_days(spec, paged.read_partition(spec, path)))
            return GapReport(
                spec.name,
                start_date,
                end_date,
                len(expected),
                missing_dates=tuple(d for d in expected if d not in observed),
                message="calendar-day query receipts, not evidence of economic completeness",
            )
        if not self._supports_gap_detection(spec):
            return GapReport(
                spec.name,
                start_date,
                end_date,
                expected_dates=0,
                skipped=True,
                message="gap detection is not defined for this dataset fetch mode",
            )

        if spec.fetch_mode == "board_day":
            open_dates = self.board_sessions(spec, start_date, end_date)
        else:
            open_dates = self._open_dates(start_date, end_date, bootstrap=bootstrap_calendar)
        if not open_dates:
            return GapReport(
                spec.name,
                start_date,
                end_date,
                expected_dates=0,
                skipped=True,
                message="no local open sessions in range; verify trade_cal coverage",
            )

        if spec.fetch_mode == "index_codes":
            frame = self._store.read_dataset(spec, start_date, end_date)
            return self._scan_index_gaps(spec, frame, open_dates, start_date, end_date)

        present_dates = self._store.present_dates(spec, start_date, end_date)
        missing = [
            date
            for date in open_dates
            if date not in present_dates and not self._has_allowed_empty_marker(spec, date)
        ]
        return GapReport(
            spec.name,
            start_date,
            end_date,
            expected_dates=len(open_dates),
            missing_dates=tuple(missing),
        )

    def _scan_index_gaps(
        self,
        spec: DatasetSpec,
        frame: DataFrame,
        open_dates: tuple[str, ...],
        start_date: str,
        end_date: str,
    ) -> GapReport:
        missing_by_code: dict[str, tuple[str, ...]] = {}
        excluded_by_code: dict[str, tuple[str, ...]] = {}
        expected_dates = 0
        if frame.empty or not {"ts_code", "trade_date"}.issubset(frame.columns):
            present: dict[str, set[str]] = {}
        else:
            work = frame[["ts_code", "trade_date"]].copy()
            work["ts_code"] = work["ts_code"].astype(str)
            work["trade_date"] = work["trade_date"].astype(str)
            present = {
                str(code): set(group["trade_date"].astype(str))
                for code, group in work.groupby("ts_code", sort=False)
            }
        for code in self._settings.data.index_codes:
            code_present = present.get(code, set())
            first_available_date = self._settings.data.index_first_available_dates.get(code)
            excluded_dates = tuple(
                date
                for date in open_dates
                if first_available_date is not None and date < first_available_date
            )
            if excluded_dates:
                excluded_by_code[code] = excluded_dates
            eligible_dates = tuple(
                date
                for date in open_dates
                if first_available_date is None or date >= first_available_date
            )
            expected_dates += len(eligible_dates)
            missing_dates = tuple(
                date
                for date in eligible_dates
                if date not in code_present and not self._has_allowed_empty_marker(spec, date, code)
            )
            if missing_dates:
                missing_by_code[code] = missing_dates
        union_missing = tuple(
            sorted({date for dates in missing_by_code.values() for date in dates})
        )
        return GapReport(
            spec.name,
            start_date,
            end_date,
            expected_dates=expected_dates,
            missing_dates=union_missing,
            missing_by_entity=missing_by_code,
            excluded_before_inception_by_entity=excluded_by_code,
        )

    def _repair_dataset_gaps(self, spec: DatasetSpec, report: GapReport) -> int:
        if spec.fetch_mode == "index_codes":
            return self._repair_index_gaps(spec, report)
        if spec.fetch_mode == "board_day":
            return sum(
                self._store.write(spec, self.board_day(spec, day)) for day in report.missing_dates
            )
        if spec.fetch_mode != "trade_date":
            return 0
        rows_written = 0
        for trade_date in report.missing_dates:
            frame = self._trade_day(spec, trade_date)
            if frame.empty:
                self._handle_empty_fetch(spec, trade_date)
                continue
            rows_written += self._store.write(spec, frame)
        return rows_written

    def _repair_index_gaps(self, spec: DatasetSpec, report: GapReport) -> int:
        rows_written = 0
        params = dict(spec.params)
        fields = fields_param(spec)
        if fields is not None:
            params["fields"] = fields
        for code, missing_dates in report.missing_by_entity.items():
            for trade_date in missing_dates:
                frame = self._query(
                    spec,
                    ts_code=code,
                    start_date=trade_date,
                    end_date=trade_date,
                    **params,
                )
                if frame.empty:
                    self._handle_empty_fetch(spec, trade_date, code)
                    continue
                rows_written += self._store.write(spec, frame)
        return rows_written

    @staticmethod
    def _supports_gap_detection(spec: DatasetSpec) -> bool:
        return (
            spec.uses_trade_calendar
            and spec.date_column is not None
            and spec.partitioning == "trade_month"
            and spec.fetch_mode in {"trade_date", "index_codes", "board_day"}
        )

    def _should_skip_snapshot_refresh(self, spec: DatasetSpec, refresh_snapshots: bool) -> bool:
        """Return whether an existing snapshot should be preserved for this update."""

        if refresh_snapshots:
            return False
        policy = self._settings.data.snapshot_refresh_policy
        if policy == "always":
            return False
        if policy == "manual":
            return True
        status = self._store.status(spec)
        if status.snapshot_age_days is None:
            return True
        return status.snapshot_age_days < self._settings.data.snapshot_refresh_ttl_days

    @staticmethod
    def _directory_failed(results: list[DownloadResult]) -> bool:
        return any(r.dataset == "concept" and r.refresh_failed for r in results)

    @staticmethod
    def _blocked_members(end_date: str) -> DownloadResult:
        return DownloadResult(
            "concept_detail",
            skipped=True,
            refresh_failed=True,
            message=f"ths_index refresh failed; refusing stale directory for {end_date}",
        )

    def _refresh_snapshot(
        self, spec: DatasetSpec, start_date: str, end_date: str
    ) -> DownloadResult:
        """Fetch a complete snapshot and replace the local copy only when valid and non-empty."""

        try:
            frames = [
                frame
                for frame in self._iter_fetch_frames(spec, start_date, end_date)
                if not frame.empty
            ]
            if not frames:
                return DownloadResult(
                    spec.name,
                    skipped=True,
                    message="snapshot refresh returned no rows; existing snapshot preserved",
                    refresh_failed=spec.name in {"concept", "concept_detail"},
                )
            frame = pd.concat(frames, ignore_index=True).drop_duplicates()
            rows_written = self._store.replace_snapshot(spec, frame)
            LOGGER.info(
                "snapshot refreshed",
                extra={"dataset": spec.name, "rows_written": rows_written},
            )
            return DownloadResult(
                spec.name,
                rows_written=rows_written,
                message="snapshot refreshed",
            )
        except TushareRequestError as error:
            if spec.name in {"concept", "concept_detail"} and not self._store.status(spec).exists:
                raise
            LOGGER.warning(
                "snapshot refresh failed; existing snapshot preserved",
                extra={"dataset": spec.name},
            )
            return DownloadResult(
                spec.name,
                skipped=True,
                message=f"{error}; existing snapshot preserved",
                refresh_failed=spec.name in {"concept", "concept_detail"},
            )

    def _download_finance(
        self,
        spec: DatasetSpec,
        start_date: str,
        end_date: str,
        publication: _PublicationWindow | None = None,
    ) -> int:
        if spec.vip_endpoint is None:
            raise ValueError(f"{spec.name} requires a VIP endpoint")
        rows_written = 0
        try:
            for frame in self._iter_finance_vip_frames(spec, start_date, end_date):
                if not frame.empty:
                    if publication:
                        publication.observe(spec, frame)
                    rows_written += self._store.write(spec, frame.drop_duplicates())
            return rows_written
        except TusharePermissionError:
            LOGGER.warning(
                "VIP finance endpoint unavailable; falling back to per-stock requests",
                extra={"dataset": spec.name, "endpoint": spec.vip_endpoint},
            )
            return rows_written + self._download_finance_fallback(
                spec, start_date, end_date, publication
            )

    def _iter_finance_vip_frames(
        self, spec: DatasetSpec, start_date: str, end_date: str
    ) -> Iterator[DataFrame]:
        if spec.vip_endpoint is None:
            return
        page_size = self._settings.data.tushare_page_size
        for period in iter_report_periods(
            start_date,
            end_date,
            self._settings.data.finance_revision_lookback_days,
        ):
            offset = 0
            while True:
                frame = self._get_client().query(
                    spec.vip_endpoint,
                    period=period,
                    limit=page_size,
                    offset=offset,
                )
                filtered = self._filter_by_date(spec, frame, start_date, end_date)
                if not filtered.empty:
                    yield filtered
                if len(frame) < page_size:
                    break
                offset += page_size

    def _download_finance_fallback(
        self,
        spec: DatasetSpec,
        start_date: str,
        end_date: str,
        publication: _PublicationWindow | None = None,
    ) -> int:
        rows_written = 0
        frames: list[DataFrame] = []
        for ts_code in self._stock_codes(start_date, end_date):
            try:
                frame = self._query(
                    spec,
                    ts_code=ts_code,
                    start_date=start_date,
                    end_date=end_date,
                )
            except TushareNoDataError:
                LOGGER.info(
                    "dataset entity skipped because Tushare returned no data",
                    extra={"dataset": spec.name, "ts_code": ts_code},
                )
                continue
            if frame.empty:
                continue
            filtered = self._filter_by_date(spec, frame, start_date, end_date)
            if publication:
                publication.observe(spec, filtered)
            frames.append(filtered)
            if len(frames) >= 100:
                rows_written += self._store.write(
                    spec, pd.concat(frames, ignore_index=True).drop_duplicates()
                )
                frames.clear()
        if frames:
            rows_written += self._store.write(
                spec, pd.concat(frames, ignore_index=True).drop_duplicates()
            )
        return rows_written

    def _download_batched(
        self,
        spec: DatasetSpec,
        start_date: str,
        end_date: str,
        publication: _PublicationWindow | None = None,
    ) -> int:
        rows_written = 0
        frames: list[DataFrame] = []
        batch_size = 100
        for frame in self._iter_fetch_frames(spec, start_date, end_date):
            if frame.empty:
                continue
            if publication:
                publication.observe(spec, frame)
            frames.append(frame)
            if len(frames) >= batch_size:
                rows_written += self._store.write(spec, pd.concat(frames, ignore_index=True))
                frames.clear()
        if frames:
            rows_written += self._store.write(spec, pd.concat(frames, ignore_index=True))
        return rows_written

    def _trade_day(self, spec: DatasetSpec, day: str, *, updating: bool = False) -> DataFrame:
        params = dict(spec.params)
        if fields := fields_param(spec):
            params["fields"] = fields
        try:
            frame = self._query(spec, trade_date=day, **params)
        except TushareNoDataError:
            if not updating or spec.allow_empty_trading_days:
                raise
            return pd.DataFrame()
        if updating and frame.empty and not set(spec.primary_key).issubset(frame):
            raise DataValidationError(f"{spec.name} unverified empty response on {day}")
        if not frame.empty and (
            "trade_date" not in frame
            or not frame.trade_date.astype("string").eq(day).fillna(False).all()
        ):
            raise DataValidationError(f"{spec.name} unexpected trade_date for {day}")
        return frame

    def _iter_fetch_frames(
        self,
        spec: DatasetSpec,
        start_date: str,
        end_date: str,
        publication: _PublicationWindow | None = None,
    ) -> Iterator[DataFrame]:
        params = dict(spec.params)
        fields = fields_param(spec)
        if fields is not None:
            params["fields"] = fields

        if spec.fetch_mode == "snapshot":
            frame = self._query(spec, **params)
            if spec.name == "concept":
                if frame.empty:
                    raise TushareNoDataError("empty response for ths_index concept directory")
                if spec.response_row_limit and len(frame) >= spec.response_row_limit:
                    raise DataValidationError("ths_index reached row limit")
                check_ths_directory(frame)
                if any(
                    key in frame and not frame[key].eq(str(value)).fillna(False).all()
                    for key, value in params.items()
                ):
                    raise DataValidationError("invalid ths_index board identity")
            yield frame
            return
        if spec.fetch_mode == "stock_basic_statuses":
            for status in self._settings.data.stock_list_statuses:
                yield self._query(spec, list_status=status, **params)
            return
        if spec.fetch_mode == "ann_date":
            # Announcement dates include non-trading days; unlock dates can be in the future.
            for ann_date in pd.date_range(start_date, end_date, freq="D").strftime("%Y%m%d"):
                frame = self._fetch_announcement_day(spec, ann_date, params)
                if not frame.empty:
                    yield frame
            return
        if spec.fetch_mode == "date_range":
            for chunk_start, chunk_end in iter_year_chunks(
                start_date, end_date, self._settings.data.date_range_chunk_years
            ):
                yield self._query(spec, start_date=chunk_start, end_date=chunk_end, **params)
            return
        if spec.fetch_mode == "ts_code_date_range":
            for ts_code in self._stock_codes(start_date, end_date):
                yield from self._iter_ts_code_date_range_frames(
                    spec, ts_code, start_date, end_date, params
                )
            return
        if spec.fetch_mode == "finance_period_vip":
            yield from self._iter_finance_vip_frames(spec, start_date, end_date)
            return
        if spec.fetch_mode == "month":
            for month in iter_months(start_date, end_date):
                yield self._query(spec, month=month, **params)
            return
        if spec.fetch_mode in {"publication_month", "publication_date_range"}:
            for month in iter_months(start_date, end_date):
                if spec.fetch_mode == "publication_month":
                    yield self._bounded_publication(spec, month, month, month=month, **params)
                else:
                    first = max(start_date, month + "01")
                    last = min(end_date, pd.Period(month, freq="M").end_time.strftime("%Y%m%d"))
                    yield self._bounded_publication(
                        spec, first, last, start_date=first, end_date=last, **params
                    )
            return
        if spec.fetch_mode == "exchange_trade_date":
            for day in self._open_dates(start_date, end_date):
                # Do not advance local coverage past a failed exchange request on this day.
                parts = {
                    exchange: self._bounded_publication(
                        spec, day, day, trade_date=day, exchange=exchange, **params
                    )
                    for exchange in MARGIN_CODE_SUFFIX
                    if exchange != "BSE" or day >= BSE_MARGIN_START
                }
                missing = [exchange for exchange, frame in parts.items() if frame.empty]
                if publication and missing and day > publication.prior:
                    # An unsuccessful HTTP response can surface as a columnless
                    # DataFrame in the SDK. That is not a publication delay.
                    if any(not set(spec.primary_key).issubset(parts[e]) for e in missing):
                        raise DataValidationError(f"{spec.name} unverified empty response on {day}")
                    publication.missing_exchanges[day] = missing
                    continue
                if publication and publication.missing_exchanges:
                    raise DataValidationError(
                        f"{spec.name} incomplete exchanges before {day}: "
                        f"{publication.missing_exchanges}"
                    )
                if len(missing) == len(parts) and not publication:
                    LOGGER.warning("no margin membership published for %s; no change", day)
                    continue
                if missing:
                    raise DataValidationError(
                        f"{spec.name} incomplete exchanges on {day}: missing={missing}"
                    )
                yield pd.concat(parts.values(), ignore_index=True)
            return
        if spec.fetch_mode == "ths_members_snapshot":
            yield self._ths_membership(spec, start_date, end_date)
            return
        if spec.fetch_mode == "board_day":
            for day in self.board_sessions(spec, start_date, end_date):
                yield self.board_day(spec, day)
            return
        if spec.fetch_mode == "trade_date":
            for trade_date in self._open_dates(start_date, end_date):
                frame = self._trade_day(spec, trade_date, updating=publication is not None)
                if frame.empty:
                    self._handle_empty_fetch(spec, trade_date)
                    continue
                yield frame
            return
        if spec.fetch_mode == "week_end_trade_date":
            for trade_date in self._period_end_open_dates(start_date, end_date, "week"):
                yield self._query(spec, trade_date=trade_date, **params)
            return
        if spec.fetch_mode == "month_end_trade_date":
            for trade_date in self._period_end_open_dates(start_date, end_date, "month"):
                yield self._query(spec, trade_date=trade_date, **params)
            return
        if spec.fetch_mode == "index_codes":
            for code in self._settings.data.index_codes:
                first_available_date = self._settings.data.index_first_available_dates.get(code)
                entity_start = max(start_date, first_available_date or start_date)
                if entity_start > end_date:
                    continue
                for chunk_start, chunk_end in iter_year_chunks(
                    entity_start, end_date, self._settings.data.date_range_chunk_years
                ):
                    frame = self._query(
                        spec,
                        ts_code=code,
                        start_date=chunk_start,
                        end_date=chunk_end,
                        **params,
                    )
                    if frame.empty:
                        for trade_date in self._open_dates(chunk_start, chunk_end):
                            self._handle_empty_fetch(spec, trade_date, code)
                        continue
                    yield frame
            return
        if spec.fetch_mode == "fund_market_snapshot":
            for market in self._settings.data.fund_markets:
                yield self._query(spec, market=market, **params)
            return
        if spec.fetch_mode == "hs_const_snapshot":
            for hs_type in self._settings.data.hs_types:
                yield self._query(spec, hs_type=hs_type, **params)
            return
        raise ValueError(f"Unsupported fetch mode: {spec.fetch_mode}")

    def board_sessions(self, spec: DatasetSpec, start: str, end: str) -> tuple[str, ...]:
        start = max(start, spec.first_available_date or start)
        if start > end:
            return ()
        cal = self._store.read_dataset(get_dataset_spec("trade_cal"), start, end)
        cal = cal.loc[cal.exchange.eq(self._settings.data.calendar_exchange)]
        flags = pd.to_numeric(cal.is_open, errors="coerce")
        if (
            sorted(cal.cal_date) != pd.date_range(start, end).strftime("%Y%m%d").tolist()
            or not flags.isin([0, 1]).all()
        ):
            raise DataValidationError(
                f"{spec.name} incomplete or invalid trade_cal for {start}..{end}"
            )
        return tuple(sorted(cal.loc[flags.eq(1), "cal_date"]))

    def board_day(
        self, spec: DatasetSpec, day: str, *, directory: DataFrame | None = None
    ) -> DataFrame:
        require_active_datasets((spec.name,))
        frame = fetch_board_day(
            self._get_client(),
            spec,
            day,
            self._settings.data.tushare_page_size,
            directory=directory,
        )
        if frame.empty:
            self._handle_empty_fetch(spec, day)
        return frame

    def _bounded_publication(
        self, spec: DatasetSpec, first: str, last: str, **params: object
    ) -> DataFrame:
        """Validate an entire provider slice before allowing any rows into storage."""

        try:
            frame = self._query(spec, **params)
        except TushareNoDataError:
            return pd.DataFrame(columns=list(spec.required_columns))
        if not len(frame):
            return frame
        if spec.response_row_limit is not None and len(frame) >= spec.response_row_limit:
            raise DataValidationError(
                f"{spec.name} reached row limit={spec.response_row_limit} for {params}; "
                "completeness cannot be guaranteed"
            )
        missing = set(spec.required_columns).difference(frame.columns)
        if missing:
            raise DataValidationError(f"{spec.name} is missing required columns: {sorted(missing)}")
        assert spec.date_column is not None
        dates = frame[spec.date_column].astype("string")
        monthly = spec.date_column == "month"
        valid_dates = (
            dates.str.fullmatch(r"[0-9]{6}" if monthly else r"[0-9]{8}", na=False)
            & dates.between(first, last)
            & pd.to_datetime(dates, format="%Y%m" if monthly else "%Y%m%d", errors="coerce").notna()
        )
        if not valid_dates.all():
            raise DataValidationError(
                f"{spec.name} returned invalid or out-of-range dates for {params}"
            )
        if "exchange" in params:
            exchange = str(params["exchange"])
            if not frame["exchange"].astype("string").eq(exchange).fillna(False).all():
                raise DataValidationError(
                    f"{spec.name} returned an unexpected exchange for {params}"
                )
            codes = frame["ts_code"].astype("string")
            if not (
                codes.str.fullmatch(r"[0-9]{6}\.[A-Z]{2}", na=False)
                & codes.str.endswith(MARGIN_CODE_SUFFIX[exchange], na=False)
            ).all():
                raise DataValidationError(
                    f"{spec.name} returned an invalid or mismatched security code for {params}"
                )
        if frame[list(spec.primary_key)].astype("string").duplicated().any():
            raise DataValidationError(f"{spec.name} returned duplicate keys for {params}")
        return frame

    def _fetch_announcement_day(
        self, spec: DatasetSpec, ann_date: str, params: dict[str, object]
    ) -> DataFrame:
        """Buffer one complete announcement day so a failed page cannot advance max_date."""

        page_size = min(
            self._settings.data.tushare_page_size,
            spec.response_row_limit or self._settings.data.tushare_page_size,
        )
        frames: list[DataFrame] = []
        seen_observations: set[str] = set()
        response_columns: set[str] | None = None
        for page in range(MAX_ANNOUNCEMENT_PAGES):
            offset = page * page_size
            try:
                frame = self._query(
                    spec, ann_date=ann_date, limit=page_size, offset=offset, **params
                )
            except TushareNoDataError:
                LOGGER.info(
                    "no further announcements for dataset date",
                    extra={"dataset": spec.name, "ann_date": ann_date, "offset": offset},
                )
                break
            if frame.empty:
                break
            received = len(frame)
            if received > page_size:
                raise DataValidationError(
                    f"{spec.name} response exceeds requested page size={page_size} "
                    f"for ann_date={ann_date} offset={offset}"
                )
            missing = [column for column in spec.required_columns if column not in frame.columns]
            if missing:
                raise DataValidationError(f"{spec.name} is missing required columns: {missing}")
            if not frame["ann_date"].astype(str).eq(ann_date).all():
                observed = frame["ann_date"].astype(str).drop_duplicates().head(5).tolist()
                raise DataValidationError(
                    f"{spec.name} returned rows with an unexpected announcement date "
                    f"for ann_date={ann_date} offset={offset}; observed={observed}"
                )
            if response_columns is not None and set(frame.columns) != response_columns:
                raise DataValidationError(f"{spec.name} response schema changed between pages")
            response_columns = set(frame.columns)
            frame = capture_observations(
                frame,
                request={
                    "endpoint": spec.endpoint,
                    "params": {
                        **params,
                        "ann_date": ann_date,
                        "limit": page_size,
                        "offset": offset,
                    },
                },
            )
            page_observations = set(frame["observation_hash"])
            if seen_observations.intersection(page_observations):
                raise DataValidationError(
                    f"{spec.name} has overlapping pagination for ann_date={ann_date} "
                    f"offset={offset}; completeness cannot be guaranteed"
                )
            seen_observations.update(page_observations)
            frames.append(frame)
            if received < page_size:
                break
        else:
            raise DataValidationError(
                f"{spec.name} exceeded announcement page budget={MAX_ANNOUNCEMENT_PAGES} "
                f"for ann_date={ann_date}; completeness cannot be guaranteed"
            )
        return merge_observations(frames) if frames else pd.DataFrame()

    def _iter_ts_code_date_range_frames(
        self,
        spec: DatasetSpec,
        ts_code: str,
        start_date: str,
        end_date: str,
        params: dict[str, object],
    ) -> Iterator[DataFrame]:
        try:
            frame = self._query(
                spec,
                ts_code=ts_code,
                start_date=start_date,
                end_date=end_date,
                **params,
            )
        except TushareNoDataError:
            LOGGER.info(
                "dataset entity range skipped because Tushare returned no data",
                extra={
                    "dataset": spec.name,
                    "ts_code": ts_code,
                    "start": start_date,
                    "end": end_date,
                },
            )
            return

        row_limit = spec.response_row_limit
        if row_limit is None or len(frame) < row_limit:
            filtered = self._filter_by_date(spec, frame, start_date, end_date)
            if not filtered.empty:
                yield filtered
            return

        open_dates = self._open_dates(start_date, end_date)
        if len(open_dates) <= 1:
            raise DataValidationError(
                f"{spec.name} returned {len(frame)} rows at its {row_limit}-row limit "
                f"for {ts_code} on {start_date}..{end_date}; completeness cannot be guaranteed"
            )
        split_index = len(open_dates) // 2
        left_end = open_dates[split_index - 1]
        right_start = open_dates[split_index]
        LOGGER.warning(
            "tushare response reached row limit; splitting date range",
            extra={
                "dataset": spec.name,
                "ts_code": ts_code,
                "start": start_date,
                "end": end_date,
                "rows": len(frame),
                "split_left_end": left_end,
                "split_right_start": right_start,
            },
        )
        yield from self._iter_ts_code_date_range_frames(spec, ts_code, start_date, left_end, params)
        yield from self._iter_ts_code_date_range_frames(
            spec, ts_code, right_start, end_date, params
        )

    def _query(self, spec: DatasetSpec, **params: object) -> DataFrame:
        frame = self._get_client().query(spec.endpoint, **params)
        if (
            spec.fetch_mode == "trade_date"
            and spec.response_row_limit is not None
            and len(frame) >= spec.response_row_limit
        ):
            raise DataValidationError(
                f"{spec.name} reached single-date row limit={spec.response_row_limit} "
                f"for {params}; completeness cannot be guaranteed"
            )
        return frame

    @staticmethod
    def _filter_by_date(
        spec: DatasetSpec, frame: DataFrame, start_date: str, end_date: str
    ) -> DataFrame:
        if frame.empty or spec.date_column is None or spec.date_column not in frame.columns:
            return frame
        dates = frame[spec.date_column].astype(str)
        return frame.loc[(dates >= start_date) & (dates <= end_date)]

    def _handle_empty_fetch(
        self,
        spec: DatasetSpec,
        trade_date: str,
        entity: str | None = None,
    ) -> None:
        """Record or warn about an empty response for an expected trading date."""

        if spec.allow_empty_trading_days:
            self._store.mark_empty_result(spec, trade_date, entity)
            LOGGER.info(
                "empty dataset response recorded as complete",
                extra={"dataset": spec.name, "trade_date": trade_date, "entity": entity},
            )
            return
        LOGGER.warning(
            "empty dataset response leaves a repairable gap",
            extra={"dataset": spec.name, "trade_date": trade_date, "entity": entity},
        )

    def _has_allowed_empty_marker(
        self,
        spec: DatasetSpec,
        trade_date: str,
        entity: str | None = None,
    ) -> bool:
        return spec.allow_empty_trading_days and self._store.has_empty_result(
            spec, trade_date, entity
        )

    def _stock_codes(self, start_date: str, end_date: str) -> tuple[str, ...]:
        stock_spec = get_dataset_spec("stock_basic")
        stock_basic = self._store.read_dataset(stock_spec)
        if stock_basic.empty:
            for frame in self._iter_fetch_frames(stock_spec, start_date, end_date):
                self._store.write(stock_spec, frame)
            stock_basic = self._store.read_dataset(stock_spec)
        if stock_basic.empty or "ts_code" not in stock_basic.columns:
            return ()
        return tuple(stock_basic["ts_code"].dropna().astype(str).sort_values().unique())

    def _open_dates(
        self, start_date: str, end_date: str, *, bootstrap: bool = True
    ) -> tuple[str, ...]:
        calendar_spec = get_dataset_spec("trade_cal")
        calendar = self._store.read_dataset(calendar_spec)
        if calendar.empty and bootstrap:
            for frame in self._iter_fetch_frames(calendar_spec, start_date, end_date):
                self._store.write(calendar_spec, frame)
            calendar = self._store.read_dataset(calendar_spec)
        open_days = calendar.loc[
            (calendar["is_open"].astype(int) == 1)
            & (calendar["cal_date"].astype(str) >= start_date)
            & (calendar["cal_date"].astype(str) <= end_date),
            "cal_date",
        ].astype(str)
        return tuple(open_days.sort_values().unique())

    def _ths_membership(self, spec: DatasetSpec, start_date: str, end_date: str) -> DataFrame:
        validate_ths_day(end_date)
        previous = self._store.read_dataset(spec)
        if "trade_date" in previous and previous.trade_date.astype(str).gt(end_date).any():
            raise DataValidationError(f"cannot backdate ths_member snapshot to {end_date}")
        concept_spec = get_dataset_spec("concept")
        concepts = self._store.read_dataset(concept_spec)
        if concepts.empty:
            for frame in self._iter_fetch_frames(concept_spec, start_date, end_date):
                if not frame.empty:
                    self._store.replace_snapshot(concept_spec, frame)
            concepts = self._store.read_dataset(concept_spec)
        check_ths_directory(concepts)
        codes = sorted(concepts.ts_code.astype(str))
        parts: list[DataFrame] = []
        gaps: dict[str, str] = {}
        failure: TushareRequestError | DataValidationError | None = None
        for index, code in enumerate(codes):
            try:
                members = fetch_ths_members(
                    self._get_client(), spec, end_date, self._settings.data.tushare_page_size, code
                )
            except (TushareRequestError, DataValidationError) as error:
                # Never retain part of a board or keep querying after a request failure.
                failure = error
                gaps[code] = (
                    "INVALID_RESPONSE"
                    if isinstance(error, DataValidationError)
                    else "REQUEST_FAILED"
                )
                gaps.update(dict.fromkeys(codes[index + 1 :], "NOT_ATTEMPTED"))
                break
            if members.empty:
                gaps[code] = "EMPTY_RESPONSE"
            else:
                parts.append(members)

        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=spec.fields)
        if gaps:
            path = quarantine_members(self._store.root, end_date, concepts, frame, gaps)
            detail = f"coverage={len(parts)}/{len(codes)}; quarantine={path}"
            if failure is not None:
                raise type(failure)(f"{failure}; {detail}") from failure
            raise TushareNoDataError(
                f"missing ths_member snapshot for {','.join(gaps)} on {end_date}; {detail}"
            )
        return frame

    def _period_end_open_dates(
        self, start_date: str, end_date: str, period: str
    ) -> tuple[str, ...]:
        open_dates = self._open_dates(start_date, end_date)
        if not open_dates:
            return ()
        frame = pd.DataFrame({"trade_date": list(open_dates)})
        dates = pd.to_datetime(frame["trade_date"], format="%Y%m%d")
        if period == "week":
            frame["period"] = dates.dt.strftime("%G%V")
        elif period == "month":
            frame["period"] = dates.dt.strftime("%Y%m")
        else:
            raise ValueError(f"Unsupported period: {period}")
        return tuple(frame.groupby("period", sort=True)["trade_date"].max().astype(str))

    def _get_client(self) -> TushareClient:
        if self._client is None:
            self._client = self._make_client(self._api_factory)
        return self._client

    def _get_research_client(self) -> TushareClient:
        if self._research_client is None:
            from ashare_quant.data.research_transport import ResearchTransport

            self._research_client = self._make_client(self._api_factory or ResearchTransport)
        return self._research_client

    def _make_client(self, factory: TushareApiFactory | None) -> TushareClient:
        limits = dict(self._settings.data.endpoint_rate_limits_per_minute)
        for endpoint in ("ths_member", "limit_list_d"):
            limits[endpoint] = min(limits.get(endpoint, 200), 200)
        return TushareClient(
            token=self._settings.tushare_token,
            api_factory=factory,
            config=TushareClientConfig(
                retry_attempts=self._settings.data.retry_attempts,
                rate_limit_per_minute=self._settings.data.rate_limit_per_minute,
                request_interval_seconds=self._settings.data.request_interval_seconds,
                backoff_base_seconds=self._settings.data.backoff_base_seconds,
                backoff_max_seconds=self._settings.data.backoff_max_seconds,
                endpoint_rate_limits_per_minute=limits,
            ),
        )

    @staticmethod
    def _with_calendar_first(dataset_names: tuple[str, ...]) -> tuple[str, ...]:
        names = list(dict.fromkeys(dataset_names))
        needs_calendar = any(get_dataset_spec(name).uses_trade_calendar for name in names)
        if needs_calendar and "trade_cal" not in names:
            names.insert(0, "trade_cal")
        if "trade_cal" in names:
            names.insert(0, names.pop(names.index("trade_cal")))
        if (
            "concept_detail" in names
            and "concept" in names
            and names.index("concept") > names.index("concept_detail")
        ):
            names.remove("concept")
            names.insert(names.index("concept_detail"), "concept")
        return tuple(names)


def fields_param(spec: DatasetSpec) -> str | None:
    """Return a comma-delimited Tushare fields argument."""

    return ",".join(spec.fields) if spec.fields else None


def today_yyyymmdd() -> str:
    """Return today's date in Tushare YYYYMMDD format."""

    return datetime.now().strftime("%Y%m%d")


def next_yyyymmdd(date_value: str | None) -> str:
    """Return the calendar day after a YYYYMMDD date string."""

    if date_value is None:
        raise ValueError("date_value is required")
    parsed = datetime.strptime(date_value, "%Y%m%d")
    return (parsed + timedelta(days=1)).strftime("%Y%m%d")


def next_month_start_yyyymmdd(month_value: str | None) -> str:
    """Return the first calendar day after a YYYYMM month string."""

    if month_value is None:
        raise ValueError("month_value is required")
    parsed = datetime.strptime(f"{month_value[:6]}01", "%Y%m%d")
    next_month = (parsed.replace(day=28) + timedelta(days=4)).replace(day=1)
    return next_month.strftime("%Y%m%d")


def iter_months(start_date: str, end_date: str) -> Iterator[str]:
    """Yield inclusive YYYYMM values intersecting a YYYYMMDD date range."""

    current = datetime.strptime(start_date[:6] + "01", "%Y%m%d")
    end = datetime.strptime(end_date[:6] + "01", "%Y%m%d")
    while current <= end:
        yield current.strftime("%Y%m")
        current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)


def iter_year_chunks(
    start_date: str, end_date: str, years_per_chunk: int
) -> Iterator[tuple[str, str]]:
    """Yield inclusive YYYYMMDD date chunks, bounded by calendar years."""

    start = datetime.strptime(start_date, "%Y%m%d")
    end = datetime.strptime(end_date, "%Y%m%d")
    current = start
    while current <= end:
        year = current.year + years_per_chunk
        anniversary = current.replace(
            year=year, day=min(current.day, monthrange(year, current.month)[1])
        )
        chunk_end = min(anniversary - timedelta(days=1), end)
        yield current.strftime("%Y%m%d"), chunk_end.strftime("%Y%m%d")
        current = chunk_end + timedelta(days=1)


def iter_report_periods(start_date: str, end_date: str, report_lookback_days: int) -> Iterator[str]:
    """Yield quarter-end report periods that may be announced in a date window."""

    start = datetime.strptime(start_date, "%Y%m%d") - timedelta(days=report_lookback_days)
    end = datetime.strptime(end_date, "%Y%m%d")
    for year in range(start.year, end.year + 1):
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            period = datetime(year, month, day)
            if start <= period <= end:
                yield period.strftime("%Y%m%d")


def build_store(root: str | Path | None, settings: AppSettings) -> ParquetDataStore:
    """Build a Parquet store from a CLI override or configured path."""

    return ParquetDataStore(
        Path(root) if root else settings.paths.parquet_store,
        calendar_exchange=settings.data.calendar_exchange,
    )
