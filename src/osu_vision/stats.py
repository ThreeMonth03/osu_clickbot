"""Percentile summaries shared by every latency and accuracy report."""

from collections.abc import Sequence

import numpy as np

LEVELS = {"p50": 50, "p95": 95, "p99": 99, "max": 100}


def percentiles(values: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Return p50, p95, p99 and max, or an empty dict without values."""
    if not len(values):
        return {}
    points = np.percentile(values, list(LEVELS.values()))
    return dict(zip(LEVELS, map(float, points), strict=True))
