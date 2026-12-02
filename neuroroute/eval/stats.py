"""Bootstrap confidence intervals. The test split is small (~45 queries), so every
reported difference needs an interval; claim only differences that survive it."""

from __future__ import annotations

import random
from statistics import mean


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Return (mean, lo, hi) for the mean of `values`."""
    if not values:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return mean(values), lo, hi


def paired_diff_ci(a: list[float], b: list[float], **kw) -> tuple[float, float, float]:
    """CI for mean(a - b) over per-query pairs (same queries, two systems)."""
    if len(a) != len(b):
        raise ValueError("paired comparison needs equal-length, aligned lists")
    return bootstrap_ci([x - y for x, y in zip(a, b)], **kw)
