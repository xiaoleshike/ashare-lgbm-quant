from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ashare_quant.cli import main
from ashare_quant.config import load_settings
from ashare_quant.config.settings import (
    AppSettings,
    PaperPortfolioSettings,
    PaperTradingSettings,
    PathSettings,
)
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.models.registry import ModelRegistry
from ashare_quant.orchestration import (
    DEFAULT_PRODUCTION_LOCK_PATH,
    acquire_production_lock,
    production_lock_path,
    production_runs_root,
    release_production_lock,
)
from ashare_quant.paper_trading import service as paper_service_module
from ashare_quant.paper_trading.service import PaperTradingService
from ashare_quant.paper_trading.signals import PaperSignal, _combine_percentile_rankings

SIGNAL_DATE = "20240102"
ENTRY_DATE = "20240103"
NEXT_DATE = "20240104"


class FixedSignals:
    def __init__(self, rankings: dict[tuple[str, str], list[tuple[str, float]]]) -> None:
        self.rankings = rankings

    def load(
        self,
        portfolio: PaperPortfolioSettings,
        as_of: str,
        production_summary_path: Path,
    ) -> PaperSignal:
        del production_summary_path
        rows = self.rankings[(portfolio.portfolio_id, as_of)]
        ranking = pd.DataFrame(
            {
                "trade_date": [as_of] * len(rows),
                "ts_code": [item[0] for item in rows],
                "prediction_score": [item[1] for item in rows],
                "rank": range(1, len(rows) + 1),
            }
        )
        return PaperSignal(
            portfolio.portfolio_id,
            as_of,
            "fixture-model",
            "fixture-feature-hash",
            f"signal-{portfolio.portfolio_id}-{as_of}",
            ranking,
        )


def test_default_configuration_creates_four_isolated_accounts(tmp_path: Path) -> None:
    settings = AppSettings(
        paths=_paths(tmp_path),
        paper_trading=PaperTradingSettings(
            portfolios=(
                PaperPortfolioSettings(
                    portfolio_id="champion_top20",
                    signal_type="champion",
                    model_id="champion",
                ),
                PaperPortfolioSettings(
                    portfolio_id="h5_top20",
                    signal_type="model",
                    model_id="h5",
                ),
                PaperPortfolioSettings(
                    portfolio_id="h10_top20",
                    signal_type="model",
                    model_id="h10",
                ),
                PaperPortfolioSettings(
                    portfolio_id="ensemble_top20",
                    signal_type="ensemble",
                    component_model_ids=("h5", "h10"),
                ),
            )
        ),
    )
    service = _service(tmp_path, settings)

    first = service.init()
    second = service.init()

    assert first.account_count == 4
    assert first.created_count == 4
    assert second.created_count == 0
    for portfolio in settings.paper_trading.portfolios:
        account = _json(tmp_path / "paper" / portfolio.portfolio_id / "account.json")
        assert account["portfolio_id"] == portfolio.portfolio_id
        assert account["broker_connected"] is False
        assert account["real_orders_generated"] is False


def test_repository_config_declares_requested_paper_portfolios() -> None:
    settings = load_settings("config/default.yaml").paper_trading

    assert [item.portfolio_id for item in settings.portfolios] == [
        "champion_top20",
        "h5_top20",
        "h10_top20",
        "ensemble_top20",
    ]
    assert all(item.top_n == 20 for item in settings.portfolios)
    assert settings.execution == "next_open"
    assert settings.lot_size == 100


def test_rebalance_is_idempotent_and_orders_execute_at_next_open(tmp_path: Path) -> None:
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})  # type: ignore[assignment]

    first = service.rebalance(SIGNAL_DATE)
    second = service.rebalance(SIGNAL_DATE)
    execution = service.execute(ENTRY_DATE)
    repeated_execution = service.execute(ENTRY_DATE)

    assert first.execution_rule == "next_open"
    assert first.orders_written == 1
    assert second.orders_written == 0
    assert execution.trades_written == 1
    assert repeated_execution.trades_written == 0
    order = pd.read_parquet(tmp_path / "paper" / "alpha" / "orders.parquet").iloc[0]
    trade = pd.read_parquet(tmp_path / "paper" / "alpha" / "trades.parquet").iloc[0]
    assert order["as_of"] == SIGNAL_DATE
    assert order["execution_rule"] == "next_open"
    assert trade["as_of"] == ENTRY_DATE
    assert trade["side"] == "buy"
    assert trade["status"] == "filled"
    assert int(trade["shares"]) % 100 == 0


def test_rebalance_does_not_require_future_trade_calendar(tmp_path: Path) -> None:
    service = paper_fixture(tmp_path)
    calendar_path = next((tmp_path / "raw" / "trade_cal").glob("**/*.parquet"))
    calendar = pd.read_parquet(calendar_path)
    calendar.loc[calendar["cal_date"].astype(str) <= SIGNAL_DATE].to_parquet(
        calendar_path, index=False
    )
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})  # type: ignore[assignment]

    result = service.rebalance(SIGNAL_DATE)

    assert result.execution_rule == "next_open"
    assert result.orders_written == 1


def test_rebalance_validates_every_portfolio_before_writing_orders(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        portfolios=(
            PaperPortfolioSettings(
                portfolio_id="alpha",
                signal_type="model",
                model_id="alpha-model",
            ),
            PaperPortfolioSettings(
                portfolio_id="beta",
                signal_type="model",
                model_id="beta-model",
            ),
        ),
    )
    _write_market_fixture(tmp_path)
    service = _service(tmp_path, settings)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})  # type: ignore[assignment]

    with pytest.raises(KeyError):
        service.rebalance(SIGNAL_DATE)

    assert not list((tmp_path / "paper").glob("*/orders.parquet"))


def test_ensemble_percentile_ranks_align_by_stock_key_not_score_order() -> None:
    first = pd.DataFrame(
        {
            "trade_date": [SIGNAL_DATE] * 3,
            "ts_code": ["000001.SZ", "000002.SZ", "000003.SZ"],
            "prediction_score": [3.0, 2.0, 1.0],
        }
    )
    second = pd.DataFrame(
        {
            "trade_date": [SIGNAL_DATE] * 3,
            "ts_code": ["000003.SZ", "000001.SZ", "000002.SZ"],
            "prediction_score": [4.0, 3.0, 1.0],
        }
    )

    result = _combine_percentile_rankings([("h5", first), ("h10", second)])
    scores = result.set_index("ts_code")["prediction_score"]

    assert scores["000001.SZ"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert scores["000002.SZ"] == pytest.approx((2.0 / 3.0 + 1.0 / 3.0) / 2.0)
    assert scores["000003.SZ"] == pytest.approx((1.0 / 3.0 + 1.0) / 2.0)


def test_ensemble_rejects_actual_stock_key_mismatch() -> None:
    first = pd.DataFrame(
        {
            "trade_date": [SIGNAL_DATE],
            "ts_code": ["000001.SZ"],
            "prediction_score": [1.0],
        }
    )
    second = first.assign(ts_code="000002.SZ")

    with pytest.raises(DataValidationError, match="universe differs"):
        _combine_percentile_rankings([("h5", first), ("h10", second)])


def test_failed_trade_commit_can_be_replayed_without_duplicate_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})  # type: ignore[assignment]
    service.rebalance(SIGNAL_DATE)
    real_append = paper_service_module.append_ledger
    failed = False

    def fail_trade_once(
        path: Path,
        rows: pd.DataFrame,
        *,
        unique_columns: tuple[str, ...],
        sort_columns: tuple[str, ...],
    ) -> int:
        nonlocal failed
        if path.name == "trades.parquet" and not failed:
            failed = True
            raise OSError("forced trade commit failure")
        return real_append(
            path,
            rows,
            unique_columns=unique_columns,
            sort_columns=sort_columns,
        )

    monkeypatch.setattr(paper_service_module, "append_ledger", fail_trade_once)
    with pytest.raises(OSError, match="forced trade commit failure"):
        service.execute(ENTRY_DATE)

    replay = service.execute(ENTRY_DATE)

    assert replay.trades_written == 1
    assert replay.equity_rows_written == 0
    assert len(pd.read_parquet(tmp_path / "paper" / "alpha" / "positions.parquet")) == 1
    assert len(pd.read_parquet(tmp_path / "paper" / "alpha" / "equity_curve.parquet")) == 1
    assert len(pd.read_parquet(tmp_path / "paper" / "alpha" / "trades.parquet")) == 1


def test_execution_applies_limits_suspension_lots_and_costs(tmp_path: Path) -> None:
    service = paper_fixture(tmp_path, top_n=3)
    service.signal_provider = FixedSignals(
        {
            ("alpha", SIGNAL_DATE): [
                ("000001.SZ", 0.9),
                ("000002.SZ", 0.8),
                ("000003.SZ", 0.7),
            ]
        }
    )  # type: ignore[assignment]

    service.rebalance(SIGNAL_DATE)
    service.execute(ENTRY_DATE)
    trades = pd.read_parquet(tmp_path / "paper" / "alpha" / "trades.parquet")
    normal = trades.loc[trades["ts_code"].eq("000001.SZ")].iloc[0]
    limit_up = trades.loc[trades["ts_code"].eq("000002.SZ")].iloc[0]
    suspended = trades.loc[trades["ts_code"].eq("000003.SZ")].iloc[0]

    assert normal["status"] == "filled"
    assert int(normal["shares"]) % 100 == 0
    assert float(normal["commission"]) == pytest.approx(float(normal["gross_value"]) * 0.00025)
    assert float(normal["slippage"]) == pytest.approx(float(normal["gross_value"]) * 0.0005)
    assert float(normal["stamp_duty"]) == 0.0
    assert limit_up["status"] == "rejected"
    assert limit_up["reason"] == "not_buyable"
    assert suspended["status"] == "rejected"
    assert suspended["reason"] == "not_buyable"


def test_limit_down_stock_cannot_be_sold_and_stamp_duty_applies_to_sell(
    tmp_path: Path,
) -> None:
    service = paper_fixture(tmp_path)
    signals = FixedSignals(
        {
            ("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)],
            ("alpha", ENTRY_DATE): [("000004.SZ", 0.9)],
            ("alpha", NEXT_DATE): [("000005.SZ", 0.9)],
        }
    )
    service.signal_provider = signals  # type: ignore[assignment]
    service.rebalance(SIGNAL_DATE)
    service.execute(ENTRY_DATE)
    service.rebalance(ENTRY_DATE)
    service.execute(NEXT_DATE)

    trades = pd.read_parquet(tmp_path / "paper" / "alpha" / "trades.parquet")
    blocked = trades.loc[trades["ts_code"].eq("000001.SZ") & trades["as_of"].eq(NEXT_DATE)].iloc[0]
    assert blocked["side"] == "sell"
    assert blocked["status"] == "rejected"
    assert blocked["reason"] == "not_sellable"

    service.rebalance(NEXT_DATE)
    service.execute("20240105")
    updated = pd.read_parquet(tmp_path / "paper" / "alpha" / "trades.parquet")
    sale = updated.loc[updated["ts_code"].eq("000001.SZ") & updated["as_of"].eq("20240105")].iloc[0]
    assert sale["status"] == "filled"
    assert float(sale["stamp_duty"]) == pytest.approx(float(sale["gross_value"]) * 0.001)


def test_portfolios_have_separate_cash_positions_and_ledgers(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        portfolios=(
            PaperPortfolioSettings(
                portfolio_id="alpha", signal_type="model", model_id="alpha-model", top_n=1
            ),
            PaperPortfolioSettings(
                portfolio_id="beta", signal_type="model", model_id="beta-model", top_n=1
            ),
        ),
    )
    _write_market_fixture(tmp_path)
    service = _service(tmp_path, settings)
    service.signal_provider = FixedSignals(
        {
            ("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)],
            ("beta", SIGNAL_DATE): [("000004.SZ", 0.9)],
        }
    )  # type: ignore[assignment]

    service.rebalance(SIGNAL_DATE)
    service.execute(ENTRY_DATE)
    report = service.report(ENTRY_DATE)

    alpha = pd.read_parquet(tmp_path / "paper" / "alpha" / "positions.parquet")
    beta = pd.read_parquet(tmp_path / "paper" / "beta" / "positions.parquet")
    summary = _json(report.summary_path)
    assert set(alpha.loc[alpha["shares"].gt(0), "ts_code"]) == {"000001.SZ"}
    assert set(beta.loc[beta["shares"].gt(0), "ts_code"]) == {"000004.SZ"}
    assert summary["portfolio_count"] == 2
    assert summary["constraints"]["broker_connected"] is False
    assert summary["constraints"]["real_orders_generated"] is False


def test_paper_trading_init_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "paths:",
                f"  raw_data: {tmp_path / 'raw'}",
                f"  processed_data: {tmp_path / 'processed'}",
                f"  parquet_store: {tmp_path / 'raw'}",
                f"  models: {tmp_path / 'models'}",
                f"  reports: {tmp_path / 'reports'}",
                f"  paper_trading: {tmp_path / 'paper'}",
                f"  runs: {tmp_path / 'runs'}",
                "paper_trading:",
                "  portfolios:",
                "    - portfolio_id: alpha",
                "      signal_type: model",
                "      model_id: alpha-model",
                "      top_n: 20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert main(["--config", str(config), "paper-trading", "init"]) == 0
    assert "paper_trading_init: accounts=1 created=1" in capsys.readouterr().out


def test_paper_cli_uses_configured_state_lock_not_repository_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    isolated = tmp_path / "isolated"
    repository.mkdir()
    monkeypatch.chdir(repository)
    repository_lock = acquire_production_lock(
        DEFAULT_PRODUCTION_LOCK_PATH, command="real production fixture"
    )
    original_owner = DEFAULT_PRODUCTION_LOCK_PATH.read_text(encoding="utf-8")
    config = _write_paper_cli_config(isolated)
    try:
        assert main(["--config", str(config), "paper-trading", "init"]) == 0
        assert DEFAULT_PRODUCTION_LOCK_PATH.read_text(encoding="utf-8") == original_owner
    finally:
        release_production_lock(repository_lock)


def test_paper_cli_blocks_on_configured_state_lock(tmp_path: Path) -> None:
    config = _write_paper_cli_config(tmp_path)
    lock = acquire_production_lock(
        production_lock_path(tmp_path / "paper"), command="isolated production fixture"
    )
    try:
        assert main(["--config", str(config), "paper-trading", "init"]) == 3
    finally:
        release_production_lock(lock)


def test_default_project_state_keeps_repository_production_lock() -> None:
    assert production_runs_root(Path("paper_trading")) == Path("runs")
    assert production_lock_path(Path("paper_trading")) == DEFAULT_PRODUCTION_LOCK_PATH


def paper_fixture(tmp_path: Path, *, top_n: int = 1) -> PaperTradingService:
    _write_market_fixture(tmp_path)
    settings = _settings(
        tmp_path,
        portfolios=(
            PaperPortfolioSettings(
                portfolio_id="alpha",
                signal_type="model",
                model_id="fixture-model",
                top_n=top_n,
            ),
        ),
    )
    return _service(tmp_path, settings)


def _service(tmp_path: Path, settings: AppSettings) -> PaperTradingService:
    config = tmp_path / "config.yaml"
    if not config.exists():
        config.write_text("project_name: paper-test\n", encoding="utf-8")
    return PaperTradingService(
        settings=settings,
        config_path=config,
        registry=ModelRegistry(tmp_path / "models"),
        raw_root=tmp_path / "raw",
        processed_root=tmp_path / "processed",
        reports_root=tmp_path / "reports",
        paper_root=tmp_path / "paper",
    )


def _settings(
    tmp_path: Path,
    *,
    portfolios: tuple[PaperPortfolioSettings, ...],
) -> AppSettings:
    return AppSettings(
        paths=_paths(tmp_path),
        paper_trading=PaperTradingSettings(
            initial_cash=100_000.0,
            portfolios=portfolios,
        ),
    )


def _paths(tmp_path: Path) -> PathSettings:
    return PathSettings(
        runs=tmp_path / "runs",
        raw_data=tmp_path / "raw",
        processed_data=tmp_path / "processed",
        parquet_store=tmp_path / "raw",
        models=tmp_path / "models",
        reports=tmp_path / "reports",
        paper_trading=tmp_path / "paper",
    )


def _write_paper_cli_config(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "paths:",
                f"  raw_data: {root / 'raw'}",
                f"  processed_data: {root / 'processed'}",
                f"  parquet_store: {root / 'raw'}",
                f"  models: {root / 'models'}",
                f"  reports: {root / 'reports'}",
                f"  paper_trading: {root / 'paper'}",
                f"  runs: {root / 'runs'}",
                "paper_trading:",
                "  portfolios:",
                "    - portfolio_id: alpha",
                "      signal_type: model",
                "      model_id: alpha-model",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return config


def _write_market_fixture(tmp_path: Path) -> None:
    codes = ("000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ")
    dates = (SIGNAL_DATE, ENTRY_DATE, NEXT_DATE, "20240105")
    _write_dataset(
        tmp_path / "raw",
        "trade_cal",
        pd.DataFrame({"exchange": "SSE", "cal_date": dates, "is_open": [1] * len(dates)}),
    )
    daily_rows: list[dict[str, object]] = []
    limit_rows: list[dict[str, object]] = []
    universe_rows: list[dict[str, object]] = []
    for date in dates:
        for index, code in enumerate(codes):
            open_price = 10.0 + index
            if date == NEXT_DATE and code == "000001.SZ":
                open_price = 9.0
            daily_rows.append(
                {
                    "trade_date": date,
                    "ts_code": code,
                    "open": open_price,
                    "close": open_price,
                }
            )
            limit_rows.append(
                {
                    "trade_date": date,
                    "ts_code": code,
                    "up_limit": open_price if date == ENTRY_DATE and code == "000002.SZ" else 99.0,
                    "down_limit": 9.0 if date == NEXT_DATE and code == "000001.SZ" else 1.0,
                }
            )
            universe_rows.append(
                {
                    "trade_date": date,
                    "ts_code": code,
                    "is_suspended": date == ENTRY_DATE and code == "000003.SZ",
                    "is_st": False,
                }
            )
    _write_dataset(tmp_path / "raw", "daily", pd.DataFrame(daily_rows))
    _write_dataset(tmp_path / "raw", "stk_limit", pd.DataFrame(limit_rows))
    _write_dataset(
        tmp_path / "processed",
        "universe_daily",
        pd.DataFrame(universe_rows),
    )


def _write_dataset(root: Path, dataset: str, frame: pd.DataFrame) -> None:
    directory = root / dataset / "year=2024" / "month=01"
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / "data.parquet", index=False)


def _dataset_path(root: Path, dataset: str) -> Path:
    return next((root / dataset).glob("**/*.parquet"))


def _json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


@pytest.mark.parametrize(
    "filename", ["positions.parquet", "equity_curve.parquet", "trades.parquet"]
)
def test_session_failure_blocks_next_day_and_report_until_recovered(
    tmp_path, monkeypatch, filename
):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})
    service.rebalance(SIGNAL_DATE)
    original = paper_service_module.append_ledger

    def broken(path, *args, **kwargs):
        if path.name == filename:
            raise OSError("injected crash")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(paper_service_module, "append_ledger", broken)
        with pytest.raises(OSError, match="injected"):
            service.execute(ENTRY_DATE)
    with pytest.raises(DataValidationError, match="uncommitted"):
        service.execute(NEXT_DATE)
    with pytest.raises(DataValidationError, match="uncommitted"):
        service.report(ENTRY_DATE)
    service.execute(ENTRY_DATE)
    service.execute(NEXT_DATE)
    equity = pd.read_parquet(tmp_path / "paper/alpha/equity_curve.parquet")
    assert len(equity) == 2
    assert (equity.equity == equity.cash + equity.holdings_value).all()
    assert equity.equity.max() < 110000


def test_no_orders_still_marks_holdings_and_commit_detects_tamper(tmp_path):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})
    service.rebalance(SIGNAL_DATE)
    service.execute(ENTRY_DATE)
    path = next((tmp_path / "raw/daily").glob("**/*.parquet"))
    daily = pd.read_parquet(path)
    daily.loc[(daily.trade_date == NEXT_DATE) & (daily.ts_code == "000001.SZ"), "close"] = 9.0
    daily.to_parquet(path, index=False)
    assert service.execute(NEXT_DATE).equity_rows_written == 1
    path = tmp_path / "paper/alpha/equity_curve.parquet"
    equity = pd.read_parquet(path)
    assert equity.iloc[-1].equity < equity.iloc[0].equity
    equity.loc[0, "cash"] += 100
    equity.to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="content mismatch"):
        service.report(NEXT_DATE)


def test_committed_session_cannot_fall_back_to_legacy_without_intent(tmp_path):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})
    service.rebalance(SIGNAL_DATE)
    service.execute(ENTRY_DATE)
    (tmp_path / "paper/alpha/sessions" / ENTRY_DATE / "pending.json").unlink()
    with pytest.raises(DataValidationError, match="invalid paper session"):
        service.report(ENTRY_DATE)


def test_partial_legacy_confirmations_block_execution(tmp_path):
    service = paper_fixture(tmp_path, top_n=2)
    service.signal_provider = FixedSignals(
        {("alpha", SIGNAL_DATE): [("000001.SZ", 0.9), ("000002.SZ", 0.8)]}
    )
    service.rebalance(SIGNAL_DATE)
    root = tmp_path / "paper/alpha"
    orders = pd.read_parquet(root / "orders.parquet")
    assert len(orders) == 2
    orders.iloc[:1].assign(cash_delta=0.0).to_parquet(root / "trades.parquet", index=False)
    with pytest.raises(DataValidationError, match="partially confirmed"):
        service.execute(ENTRY_DATE)


@pytest.mark.parametrize(
    "dataset,code", [("stk_limit", "000002.SZ"), ("universe_daily", "000003.SZ")]
)
def test_missing_execution_constraint_never_fills(tmp_path, dataset, code):
    service = paper_fixture(tmp_path)
    base = "processed" if dataset == "universe_daily" else "raw"
    path = next((tmp_path / base / dataset).glob("**/*.parquet"))
    frame = pd.read_parquet(path)
    frame.loc[~((frame.trade_date == ENTRY_DATE) & (frame.ts_code == code))].to_parquet(
        path, index=False
    )
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [(code, 0.9)]})
    service.rebalance(SIGNAL_DATE)
    service.execute(ENTRY_DATE)
    trades = pd.read_parquet(tmp_path / "paper/alpha/trades.parquet")
    assert not trades.status.eq("filled").any()


def _paper_bytes(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _two_accounts(tmp_path):
    settings = _settings(
        tmp_path,
        portfolios=tuple(
            PaperPortfolioSettings(portfolio_id=name, signal_type="model", model_id=name)
            for name in ("alpha", "beta")
        ),
    )
    _write_market_fixture(tmp_path)
    service = _service(tmp_path, settings)
    service.signal_provider = FixedSignals(
        {
            (name, day): [("000001.SZ", 0.9)]
            for name in ("alpha", "beta")
            for day in (SIGNAL_DATE, ENTRY_DATE)
        }
    )
    return service


def test_later_empty_execution_forbids_order_backfill_or_daily_replay(tmp_path, monkeypatch):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", ENTRY_DATE): [("000001.SZ", 0.9)]})
    monkeypatch.setattr(paper_service_module, "require_paper_source", lambda *args: None)
    assert service.execute(NEXT_DATE).equity_rows_written == 1
    original = _paper_bytes(service.paper_root)
    for operation in (service.execute, service.rebalance, service.run_daily):
        with pytest.raises(DataValidationError, match="cannot backdate"):
            operation(ENTRY_DATE)
        assert _paper_bytes(service.paper_root) == original
    assert not (service.reports_root / "paper_trading_daily").exists()


def test_unexecuted_order_cannot_be_skipped_or_used_for_same_day_execution(tmp_path):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", ENTRY_DATE): [("000001.SZ", 0.9)]})
    service.rebalance(ENTRY_DATE)
    original = _paper_bytes(service.paper_root)
    with pytest.raises(DataValidationError, match="same-day"):
        service.execute(ENTRY_DATE)
    with pytest.raises(DataValidationError, match="overdue"):
        service.rebalance(NEXT_DATE)
    with pytest.raises(DataValidationError, match="overdue"):
        service.execute("20240105")
    assert _paper_bytes(service.paper_root) == original
    assert service.execute(NEXT_DATE).trades_written == 1
    service.execute("20240105")
    complete = _paper_bytes(service.paper_root)
    assert service.rebalance(ENTRY_DATE).orders_written == 0
    assert service.execute(NEXT_DATE).trades_written == 0
    assert _paper_bytes(service.paper_root) == complete


def test_late_orders_in_preexisting_ledger_cannot_hide_behind_empty_commit(tmp_path):
    service = paper_fixture(tmp_path / "ledger")
    service.execute(ENTRY_DATE)
    # Simulate the former writer inserting yesterday's orders after the empty execution.
    late = paper_fixture(tmp_path / "late")
    late.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})
    late.rebalance(SIGNAL_DATE)
    orders = Path("alpha/orders.parquet")
    (service.paper_root / orders).write_bytes((late.paper_root / orders).read_bytes())
    original = _paper_bytes(service.paper_root)
    for day in (ENTRY_DATE, NEXT_DATE):
        with pytest.raises(DataValidationError, match="receipts differ"):
            service.execute(day)
    assert _paper_bytes(service.paper_root) == original


def test_cross_portfolio_partial_signal_requires_same_date_repair(tmp_path, monkeypatch):
    service = _two_accounts(tmp_path)
    append = paper_service_module.append_ledger

    def injected(path, *args, **kwargs):
        if path.parent.name == "beta" and path.name == "orders.parquet":
            raise OSError("order publication interrupted")
        return append(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(paper_service_module, "append_ledger", injected)
        with pytest.raises(OSError, match="interrupted"):
            service.rebalance(SIGNAL_DATE)
    original = _paper_bytes(service.paper_root)
    with pytest.raises(DataValidationError, match="incomplete paper signal"):
        service.execute(ENTRY_DATE)
    assert _paper_bytes(service.paper_root) == original
    assert service.rebalance(SIGNAL_DATE).orders_written == 1
    assert service.execute(ENTRY_DATE).trades_written == 2


def test_backdate_checks_all_portfolios_before_first_append(tmp_path):
    service = _two_accounts(tmp_path)
    service.rebalance(ENTRY_DATE)
    (service.paper_root / "alpha/orders.parquet").unlink()
    before = _paper_bytes(service.paper_root)
    with pytest.raises(DataValidationError, match="cannot backdate"):
        service.rebalance(SIGNAL_DATE)
    assert _paper_bytes(service.paper_root) == before


def test_rebalance_conflict_in_last_portfolio_prevents_partial_order_publication(tmp_path):
    service = _two_accounts(tmp_path)
    service.rebalance(SIGNAL_DATE)
    (service.paper_root / "alpha/orders.parquet").unlink()
    service.signal_provider.rankings["beta", SIGNAL_DATE] = [("000004.SZ", 0.5)]
    before = _paper_bytes(service.paper_root)
    with pytest.raises(DataValidationError, match="different targets"):
        service.rebalance(SIGNAL_DATE)
    assert _paper_bytes(service.paper_root) == before


def test_daily_retries_rebalance_without_reexecuting_a_settled_open(tmp_path, monkeypatch):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})
    service.rebalance(SIGNAL_DATE)
    monkeypatch.setattr(paper_service_module, "require_paper_source", lambda *args: None)
    with pytest.raises(KeyError):
        service.run_daily(ENTRY_DATE)
    commit = service.paper_root / "alpha/sessions" / ENTRY_DATE / "commit.json"
    first = commit.read_bytes()
    service.signal_provider.rankings["alpha", ENTRY_DATE] = [("000004.SZ", 0.8)]
    result = service.run_daily(ENTRY_DATE)
    assert result.execution.trades_written == result.execution.equity_rows_written == 0
    assert result.rebalance.orders_written == 2
    assert commit.read_bytes() == first


def test_non_session_never_settles_due_orders(tmp_path):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})
    service.rebalance(SIGNAL_DATE)
    before = _paper_bytes(service.paper_root)
    path = _dataset_path(tmp_path / "raw", "trade_cal")
    frame = pd.read_parquet(path)
    frame.loc[frame.cal_date.eq(ENTRY_DATE), "is_open"] = 0
    frame.to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="not an open"):
        service.execute(ENTRY_DATE)
    assert _paper_bytes(service.paper_root) == before
    assert service.execute(NEXT_DATE).trades_written == 1


def test_matched_order_ids_do_not_hide_wrong_legacy_security_or_omitted_receipt(tmp_path):
    service = paper_fixture(tmp_path, top_n=2)
    service.signal_provider = FixedSignals(
        {("alpha", SIGNAL_DATE): [("000001.SZ", 0.9), ("000002.SZ", 0.8)]}
    )
    service.rebalance(SIGNAL_DATE)
    service.execute(ENTRY_DATE)
    root = service.paper_root / "alpha"
    (root / "sessions").rename(tmp_path / "removed_markers")
    assert service.execute(ENTRY_DATE).trades_written == 0
    trades = pd.read_parquet(root / "trades.parquet")
    for changed in (trades.assign(ts_code="wrong"), trades.iloc[:1]):
        changed.to_parquet(root / "trades.parquet", index=False)
        before = _paper_bytes(root)
        for day in (ENTRY_DATE, NEXT_DATE):
            with pytest.raises(DataValidationError, match="receipts differ|partially confirmed"):
                service.execute(day)
        assert _paper_bytes(root) == before


def test_cross_account_pending_identity_checked_before_new_executions(tmp_path):
    service = _two_accounts(tmp_path)
    service.rebalance(SIGNAL_DATE)
    pending = service.paper_root / "beta/sessions" / ENTRY_DATE / "pending.json"
    pending.parent.mkdir(parents=True)
    pending.write_text(json.dumps({"run_id": "wrong", "as_of": ENTRY_DATE}))
    before = _paper_bytes(service.paper_root)
    with pytest.raises(DataValidationError, match="recovery identity changed"):
        service.execute(ENTRY_DATE)
    assert _paper_bytes(service.paper_root) == before


@pytest.mark.parametrize("changed", ["prices", "config", "legacy"])
def test_recovery_checks_already_committed_account_before_next_intent(
    tmp_path, monkeypatch, changed
):
    service = _two_accounts(tmp_path)
    service.rebalance(SIGNAL_DATE)
    write = paper_service_module.atomic_write_json
    beta = service.paper_root / "beta/sessions" / ENTRY_DATE / "pending.json"

    def interrupt(path, *args, **kwargs):
        if path == beta:
            raise OSError("interrupted before second intent")
        return write(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(paper_service_module, "atomic_write_json", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            service.execute(ENTRY_DATE)
    alpha = service.paper_root / "alpha/sessions" / ENTRY_DATE
    assert (alpha / "commit.json").exists() and not beta.exists()
    daily = _dataset_path(service.raw_root, "daily")
    prices = pd.read_parquet(daily)
    config = service.config_path.read_bytes()
    if changed == "prices":
        modified = prices.copy()
        modified.loc[modified.trade_date.eq(ENTRY_DATE), "open"] += 0.1
        modified.to_parquet(daily, index=False)
    elif changed == "config":
        service.config_path.write_text("project_name: changed\n")
    else:
        alpha.rename(tmp_path / "removed_markers")

    before = _paper_bytes(service.paper_root)
    with pytest.raises(DataValidationError, match="recovery identity"):
        service.execute(ENTRY_DATE)
    assert _paper_bytes(service.paper_root) == before

    if changed == "legacy":
        (tmp_path / "removed_markers").rename(alpha)
    service.config_path.write_bytes(config)
    prices.to_parquet(daily, index=False)
    recovered = service.execute(ENTRY_DATE)
    assert recovered.equity_rows_written == recovered.trades_written == 1
    complete = _paper_bytes(service.paper_root)
    service.config_path.write_text("project_name: changed\n")
    assert service.execute(ENTRY_DATE).trades_written == 0
    assert _paper_bytes(service.paper_root) == complete


@pytest.mark.parametrize("kind", ["missing", "duplicate", "invalid", "other_exchange"])
def test_unverified_calendar_cannot_move_due_orders_to_later_open(tmp_path, kind):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})
    service.rebalance(SIGNAL_DATE)
    before = _paper_bytes(service.paper_root)
    path = _dataset_path(tmp_path / "raw", "trade_cal")
    frame = pd.read_parquet(path)
    entry = frame.cal_date.eq(ENTRY_DATE)
    if kind == "missing":
        frame = frame.loc[~entry]
    elif kind == "duplicate":
        frame = pd.concat([frame, frame.loc[entry]])
    elif kind == "invalid":
        frame.loc[entry, "is_open"] = 2
    else:
        frame.loc[entry, "exchange"] = "SZSE"
    frame.to_parquet(path, index=False)
    with pytest.raises(DataValidationError, match="unverified paper session calendar"):
        service.execute(NEXT_DATE)
    assert _paper_bytes(service.paper_root) == before


def test_empty_open_then_first_purchase_preserves_first_commit(tmp_path):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", ENTRY_DATE): [("000001.SZ", 0.9)]})
    assert service.execute(ENTRY_DATE).trades_written == 0
    root = service.paper_root / "alpha"
    commit = root / "sessions" / ENTRY_DATE / "commit.json"
    original = commit.read_bytes()
    assert service.rebalance(ENTRY_DATE).orders_written == 1
    assert service.execute(NEXT_DATE).trades_written == 1
    assert service.execute(NEXT_DATE).equity_rows_written == 0
    service.report(NEXT_DATE)
    assert commit.read_bytes() == original
    equity = pd.read_parquet(root / "equity_curve.parquet")
    assert equity.holdings_value.iloc[0] == 0 and equity.holdings_value.iloc[1] > 0
    assert equity.nav.iloc[0] == 1


def test_integer_open_from_old_writer_blocks_append_before_any_writes(tmp_path, monkeypatch):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", ENTRY_DATE): [("000001.SZ", 0.9)]})
    build_equity = service._equity_row
    with monkeypatch.context() as old_writer:
        old_writer.setattr(
            service,
            "_equity_row",
            lambda *args, **kwargs: build_equity(*args, **kwargs).astype({"holdings_value": int}),
        )
        service.execute(ENTRY_DATE)
    assert service.execute(ENTRY_DATE).equity_rows_written == 0
    service.rebalance(ENTRY_DATE)
    before = _paper_bytes(service.paper_root)
    with pytest.raises(DataValidationError, match="integer paper holdings ledger"):
        service.execute(NEXT_DATE)
    assert _paper_bytes(service.paper_root) == before
