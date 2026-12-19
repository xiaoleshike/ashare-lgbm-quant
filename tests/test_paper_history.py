"""Read-back compatibility for multiple immutable account sessions."""

from collections import Counter

import pandas as pd
import pytest
from tests.test_paper_trading import ENTRY_DATE, NEXT_DATE, SIGNAL_DATE, FixedSignals, paper_fixture

from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.paper_trading import sessions


def test_one_read_per_ledger_validates_earlier_run_and_empty_trade_session(tmp_path, monkeypatch):
    service = paper_fixture(tmp_path)
    service.signal_provider = FixedSignals({("alpha", SIGNAL_DATE): [("000001.SZ", 0.9)]})
    service.rebalance(SIGNAL_DATE)
    service.execute(ENTRY_DATE)
    service.execute(NEXT_DATE)
    root = tmp_path / "paper/alpha"
    calls = Counter()
    read = sessions.read_ledger

    def track(path):
        calls[path.stem] += 1
        return read(path)

    monkeypatch.setattr(sessions, "read_ledger", track)
    sessions.validate_account_history(root, "99991231")
    assert calls == {"trades": 1, "positions": 1, "equity_curve": 1}
    trades = root / "trades.parquet"
    rows = pd.read_parquet(trades)
    rows.loc[0, "shares"] += 100
    rows.to_parquet(trades, index=False)
    with pytest.raises(DataValidationError, match="content mismatch"):
        sessions.validate_account_history(root, "99991231")
