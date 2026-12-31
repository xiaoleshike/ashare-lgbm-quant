from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from ashare_quant.config import load_settings
from ashare_quant.data.exceptions import DataValidationError
from ashare_quant.data.ranking_time import time_exclusion
from ashare_quant.features.builder import build_feature_frame
from ashare_quant.features.registry import FEATURE_REGISTRY, secure_registry
from ashare_quant.models.feature_lists import validate_feature_names

DAY = "20251215"
CUTOFF = datetime.fromisoformat("2025-12-15T19:30:00+08:00")


@pytest.mark.parametrize(
    "dataset",
    [
        "ths_hot",
        "dc_hot",
        "board_ranking_section",
        "dc_index",
        "dc_daily",
        "dc_member",
        "moneyflow_ind_dc",
    ],
)
def test_no_model_path_even_via_ranking_transforms(dataset):
    base = replace(FEATURE_REGISTRY[0], name="raw_rank", source_datasets=(dataset,))
    indirect = replace(FEATURE_REGISTRY[0], name="converted", required_source_columns=("raw_rank",))
    assert not any(s.enabled or s.point_in_time_safe for s in secure_registry([indirect, base]))
    with pytest.raises(DataValidationError, match="disabled or unknown"):
        validate_feature_names((dataset,), Path("features"))
    with pytest.raises(DataValidationError, match="research-only"):
        build_feature_frame(
            {dataset: pd.DataFrame()}, load_settings("config/default.yaml"), DAY, DAY
        )


def test_shanghai_cutoff_including_stored_cross_day_case():
    assert time_exclusion(DAY, "2025-12-16 09:56:54", None, CUTOFF) == "CROSS_DAY"
    assert time_exclusion(DAY, "2025-12-15 19:30:01", None, CUTOFF) == "AFTER_CUTOFF"
    ranked = "2025-12-15 19:30:00"
    assert time_exclusion(DAY, ranked, None, CUTOFF) == "AVAILABILITY_UNVERIFIED"
    assert time_exclusion(DAY, ranked, CUTOFF, CUTOFF) is None
    assert time_exclusion(DAY, ranked, CUTOFF.replace(second=1), CUTOFF) == "RECEIVED_AFTER_CUTOFF"
    assert time_exclusion(DAY, ranked, CUTOFF.replace(minute=29), CUTOFF) == "CLOCK_CONFLICT"
    assert time_exclusion(DAY, "19:30:00", CUTOFF, CUTOFF) == "INVALID_RANK_TIME"
    with pytest.raises(DataValidationError, match="timezone"):
        time_exclusion(DAY, ranked, CUTOFF, CUTOFF.replace(tzinfo=None))
