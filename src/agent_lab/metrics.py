"""Small statistics helpers."""

from __future__ import annotations

from typing import Sequence, Tuple


def percentiles(values: Sequence[float]) -> Tuple[float, float]:
    """Return (p50, p95) using linear interpolation."""
    if not values:
        return 0.0, 0.0
    ordered = sorted(float(v) for v in values)

    def at(q: float) -> float:
        rank = (q / 100.0) * (len(ordered) - 1)
        low, high = int(rank // 1), min(int(rank // 1) + 1, len(ordered) - 1)
        frac = rank - low
        return ordered[low] + (ordered[high] - ordered[low]) * frac

    return at(50), at(95)
