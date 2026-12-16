"""Multiple-comparison corrections.

Testing many metrics, or many versions against one control, makes a false
"win" likely by chance alone: with ten independent tests at α = 0.05 the
chance of at least one false positive is about 40%. These corrections keep the
family-wise error rate at α.
"""

from __future__ import annotations

from typing import Sequence


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the original order.

    Sort the p-values, multiply the i-th smallest (0-based) by ``m - i``, then
    make the sequence non-decreasing and cap it at 1. Rejecting where the
    adjusted p-value is below α controls the family-wise error rate at α and is
    never less powerful than plain Bonferroni.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def bonferroni(p_values: Sequence[float]) -> list[float]:
    """Bonferroni adjusted p-values: each multiplied by the number of tests, capped at 1."""
    m = len(p_values)
    return [min(1.0, p * m) for p in p_values]
