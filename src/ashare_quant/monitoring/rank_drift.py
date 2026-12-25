"""Shape diagnostics for tied, discrete cross-sectional percentile ranks."""

from __future__ import annotations

from itertools import combinations
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

type Record = dict[str, Any]


def is_discrete_rank(feature: str) -> bool:
    return feature.startswith("cs_rank_positive_ret_ratio_")


def _profile(values: pd.Series) -> Record:
    ranks = values.dropna().astype(float)
    profile: Record = {"valid": len(ranks), "missing_ratio": float(values.isna().mean())}
    if ranks.empty:
        return {**profile, "status": "NO_VALID_RANKS"}
    if not np.allclose(ranks, ranks.rank(method="average", pct=True), atol=1e-12, rtol=0):
        return {**profile, "status": "RANK_POPULATION_UNVERIFIED"}
    counts = ranks.value_counts().sort_index()
    masses = counts.to_numpy(dtype=float) / len(ranks)
    return {
        **profile,
        "status": "VERIFIED",
        "distinct": len(counts),
        "ordered_counts": counts.tolist(),
        "largest_group_share": float(masses.max()),
        "same_rank_probability": float(masses @ masses),
    }


def _distance(left: Record, right: Record) -> float:
    # Compare quantile functions at the union of their jumps. Each tie block sits
    # at its probability midpoint, removing the sample-size offset 1/(2*n).
    def edges(profile: Record) -> np.ndarray:
        return np.cumsum(profile["ordered_counts"]) / int(profile["valid"])

    a, b = edges(left), edges(right)
    cuts = np.unique(np.r_[0.0, a, b])

    def midpoint(bounds: np.ndarray) -> np.ndarray:
        centers = bounds - np.diff(bounds, prepend=0.0) / 2
        return centers[np.searchsorted(bounds, cuts[1:])]

    return float(np.diff(cuts) @ np.abs(midpoint(a) - midpoint(b)))


def rank_diagnostic(
    name: str,
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    history: dict[str, pd.DataFrame],
    required: int,
) -> Record:
    """Use observed ties only. Underlying positive-day counts are not identifiable."""
    fixed, today = _profile(baseline[name]), _profile(current[name])
    prior = {day: _profile(frame[name]) for day, frame in history.items()}
    result: Record = {
        "feature": name,
        "method": "tie_midpoint_wasserstein_v1",
        "fixed": fixed,
        "current": today,
        "history": prior,
    }
    if any(p["status"] != "VERIFIED" for p in (fixed, today)):
        return {**result, "status": "UNVERIFIED"}
    result.update(
        fixed_distance=_distance(fixed, today),
        missing_ratio_delta=today["missing_ratio"] - fixed["missing_ratio"],
    )
    if any(p["status"] != "VERIFIED" for p in prior.values()):
        return {**result, "status": "HISTORY_UNVERIFIED"}
    if len(prior) < required:
        return {**result, "status": "WARMUP"}
    return {
        **result,
        "status": "READY",
        "median_distance_to_history": median(_distance(p, today) for p in prior.values()),
        "median_prior_pair_distance": median(
            _distance(a, b) for a, b in combinations(prior.values(), 2)
        ),
    }
