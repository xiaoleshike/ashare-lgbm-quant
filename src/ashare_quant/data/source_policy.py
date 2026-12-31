"""Source retirement is independent of schema availability for historical audits."""

from collections.abc import Iterable

from ashare_quant.data.exceptions import DataValidationError

RETIRED_DATASETS = frozenset({"dc_index", "dc_daily", "dc_member", "dc_hot", "moneyflow_ind_dc"})


def require_active_datasets(names: Iterable[str]) -> None:
    """Reject the entire batch before requesting dependencies or touching storage."""
    retired = RETIRED_DATASETS.intersection(names)
    if retired:
        raise DataValidationError(f"retired datasets (read-only): {', '.join(sorted(retired))}")
