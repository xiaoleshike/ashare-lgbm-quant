"""Stream the existing canonical JSON array identity without materializing millions of dicts."""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from ashare_quant.models.shadow.storage import _canonical_value


def frame_hash(frame: pd.DataFrame, *, integral: bool = False) -> str:
    """Equivalent to canonical_payload_hash(normalized.to_dict("records"))."""
    columns = sorted(frame.columns)
    digest = hashlib.sha256(b"[")
    for start in range(0, len(frame), 32768):
        chunk = frame.iloc[start : start + 32768].loc[:, columns]
        values = chunk.astype(object).where(chunk.notna(), None)
        encoded: list[list[object]] = []
        for name in columns:
            column = values[name].tolist()
            if integral:
                column = [
                    int(value) if isinstance(value, float) and value.is_integer() else value
                    for value in column
                ]
            encoded.append(
                [
                    value if value is None or isinstance(value, str) else _canonical_value(value)
                    for value in column
                ]
            )
        rows = [dict(zip(columns, row, strict=True)) for row in zip(*encoded, strict=True)]
        if start:
            digest.update(b",")
        digest.update(json.dumps(rows, ensure_ascii=True, separators=(",", ":"))[1:-1].encode())
    digest.update(b"]")
    return digest.hexdigest()
