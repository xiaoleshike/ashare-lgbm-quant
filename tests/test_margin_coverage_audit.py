import csv
import hashlib

import pandas as pd
import pytest
from scripts.data_checks.audit_margin_coverage import run


def test_previous_session_coverage_keeps_unobserved_keys(tmp_path, capsys):
    def partition(name, rows):
        path = tmp_path / name / "year=2024/month=01"
        path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path / "data.parquet", index=False)
        return tmp_path / name

    u = partition(
        "u",
        {
            "trade_date": ["20240108"] * 2,
            "ts_code": ["A", "B"],
            "exchange": ["SSE"] * 2,
            "in_model_universe": [True] * 2,
        },
    )
    (u / "_manifest.json").write_bytes(b"{}")
    h = hashlib.sha256(b"{}").hexdigest()
    c = partition(
        "c",
        {
            "exchange": ["SSE"],
            "is_open": [1],
            "cal_date": ["20240108"],
            "pretrade_date": ["20240105"],
        },
    )
    detail = {
        "trade_date": ["20240105", "20240108"],
        "ts_code": ["A", "B"],
        "rzmre": [1, 2],
        "rzche": [None, 2],
        "rzye": [1, 2],
        "rqye": [0, 2],
    }
    d = partition("d", detail)
    run(u, h, c, d)
    (row,) = csv.DictReader(capsys.readouterr().out.splitlines())
    assert row["model_keys"] == "2"
    assert row["same_day_rows"] == row["prev_session_rows"] == row["prev_short_zero"] == "1"
    assert row["prev_net_buy_inputs"] == "0"
    with pytest.raises(ValueError, match="manifest mismatch"):
        run(u, "incorrect", c, d)
    partition("d", {k: v * 2 for k, v in detail.items()})
    with pytest.raises(ValueError, match="ambiguous detail key"):
        run(u, h, c, d)
    partition(
        "c",
        {
            "exchange": ["SSE"],
            "is_open": [1],
            "cal_date": ["20240108"],
            "pretrade_date": ["20240109"],
        },
    )
    with pytest.raises(ValueError, match="inconsistent previous session"):
        run(u, h, c, d)
