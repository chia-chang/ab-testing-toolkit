"""Plan an experiment before it starts: how many users, and how many days?

Running a test that is too small is the most common way experiments fail: the
real effect is there, but the test can't see it, and the team concludes "no
difference". These functions answer the planning questions up front.

Formulas are the standard normal-approximation ones for a two-sided test of
two independent groups (e.g. Kohavi, Tang & Xu, *Trustworthy Online
Controlled Experiments*, 2020).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import stats


@dataclass(frozen=True)
class SamplePlan:
    n_control: int
    n_treatment: int
    baseline: float
    target: float
    alpha: float
    power: float
    treatment_share: float

    @property
    def n_total(self) -> int:
        return self.n_control + self.n_treatment

    def days_needed(self, daily_users: float) -> int:
        """Days to reach the sample size, if ``daily_users`` new users enter the test each day."""
        if daily_users <= 0:
            raise ValueError("daily_users must be positive.")
        return math.ceil(self.n_total / daily_users)


def _z(alpha: float, power: float) -> tuple[float, float]:
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be between 0 and 1.")
    return stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)


def sample_size_proportion(
    baseline: float,
    min_relative_lift: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    treatment_share: float = 0.5,
    min_absolute_lift: float | None = None,
) -> SamplePlan:
    """Users needed to detect a change in a conversion rate.

    Give the change either as ``min_relative_lift`` (0.10 = a 10% relative
    lift, 10% -> 11%) or ``min_absolute_lift`` (0.01 = one percentage point).

    Uses the classic two-proportion formula with the pooled rate under the
    null hypothesis::

        n_c = [z_a * sqrt(p_bar (1-p_bar) (1 + 1/k)) + z_b * sqrt(p1 (1-p1) + p2 (1-p2) / k)]^2 / (p2 - p1)^2

    where ``k = n_t / n_c`` and ``p_bar`` is the allocation-weighted average
    rate. With a 50/50 split this is the familiar textbook version.
    """
    if (min_relative_lift is None) == (min_absolute_lift is None):
        raise ValueError("Give exactly one of min_relative_lift or min_absolute_lift.")
    if not 0 < baseline < 1:
        raise ValueError("baseline must be a rate between 0 and 1.")
    target = baseline * (1 + min_relative_lift) if min_relative_lift is not None \
        else baseline + min_absolute_lift
    if not 0 < target < 1 or target == baseline:
        raise ValueError("The target rate must differ from the baseline and stay between 0% and 100%.")
    if not 0 < treatment_share < 1:
        raise ValueError("treatment_share must be between 0 and 1.")
    za, zb = _z(alpha, power)
    k = treatment_share / (1 - treatment_share)  # n_t = k * n_c
    p_bar = (baseline + k * target) / (1 + k)
    num = (za * math.sqrt(p_bar * (1 - p_bar) * (1 + 1 / k))
           + zb * math.sqrt(baseline * (1 - baseline) + target * (1 - target) / k))
    n_c = math.ceil(num**2 / (target - baseline) ** 2)
    return SamplePlan(n_c, math.ceil(k * n_c), baseline, target, alpha, power, treatment_share)


def sample_size_mean(
    baseline_mean: float,
    std: float,
    min_relative_lift: float,
    alpha: float = 0.05,
    power: float = 0.8,
    treatment_share: float = 0.5,
    variance_reduction: float = 0.0,
) -> SamplePlan:
    """Users needed to detect a relative lift in an average (e.g. spend per user).

    ``variance_reduction`` is the share of variance CUPED is expected to remove
    (e.g. 0.5 if pre-experiment data explains half the variation); it shrinks
    the required sample proportionally.
    """
    if std <= 0 or baseline_mean == 0 or min_relative_lift == 0:
        raise ValueError("std must be positive and baseline_mean, min_relative_lift non-zero.")
    if not 0 <= variance_reduction < 1:
        raise ValueError("variance_reduction must be in [0, 1).")
    if not 0 < treatment_share < 1:
        raise ValueError("treatment_share must be between 0 and 1.")
    za, zb = _z(alpha, power)
    k = treatment_share / (1 - treatment_share)
    delta = baseline_mean * min_relative_lift
    var = std**2 * (1 - variance_reduction) * (1 + 1 / k)
    n_c = math.ceil((za + zb) ** 2 * var / delta**2)
    return SamplePlan(n_c, math.ceil(k * n_c), baseline_mean, baseline_mean + delta,
                      alpha, power, treatment_share)


def detectable_lift(
    baseline: float,
    n_control: int,
    alpha: float = 0.05,
    power: float = 0.8,
    treatment_share: float = 0.5,
) -> float:
    """Smallest relative lift in a conversion rate that a test of this size can reliably detect.

    The inverse of :func:`sample_size_proportion`: "we only have 14 days of
    traffic, what's the smallest improvement we could catch?"
    """
    if n_control <= 0 or not 0 < baseline < 1:
        raise ValueError("n_control must be positive and baseline a rate.")
    lo, hi = 1e-6, (1 / baseline - 1) - 1e-9
    if sample_size_proportion(baseline, hi, alpha, power, treatment_share).n_control > n_control:
        return float("inf")
    for _ in range(100):  # bisection on the monotone sample-size curve
        mid = (lo + hi) / 2
        if sample_size_proportion(baseline, mid, alpha, power, treatment_share).n_control > n_control:
            lo = mid
        else:
            hi = mid
    return hi
