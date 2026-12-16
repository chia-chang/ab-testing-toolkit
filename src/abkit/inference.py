"""Statistical tests comparing a treatment group against a control group.

Every function returns a :class:`MetricResult` with the same shape, so the
report layer does not need to know which test produced it.

Conventions
-----------
* ``diff`` is always ``treatment - control`` in the metric's own units
  (percentage points for rates).
* ``relative_lift`` is ``diff / control_mean``.
* Confidence intervals are two-sided at ``1 - alpha``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

MetricType = Literal["binary", "continuous"]


@dataclass(frozen=True)
class MetricResult:
    metric: str
    method: str
    control_n: int
    treatment_n: int
    control_mean: float
    treatment_mean: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    alpha: float
    is_rate: bool = False
    """True when the metric is a proportion (shown as percentages)."""
    p_adjusted: float | None = None
    """p-value after a multiple-comparison correction (Holm), when one was applied."""

    @property
    def relative_lift(self) -> float:
        if self.control_mean == 0:
            return float("nan")
        return self.diff / self.control_mean

    @property
    def relative_ci(self) -> tuple[float, float]:
        """CI on the relative lift, treating the control mean as fixed.

        This is an approximation that is good when the control mean is
        estimated precisely (large samples), which is the normal case for
        online experiments.
        """
        if self.control_mean == 0:
            return (float("nan"), float("nan"))
        return (self.ci_low / self.control_mean, self.ci_high / self.control_mean)

    @property
    def is_significant(self) -> bool:
        p = self.p_value if self.p_adjusted is None else self.p_adjusted
        return p < self.alpha


def _as_array(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("Group has no non-missing observations.")
    return arr


def two_proportion_ztest(
    control,
    treatment,
    metric: str = "metric",
    alpha: float = 0.05,
) -> MetricResult:
    """Compare conversion rates of two groups.

    ``control`` and ``treatment`` are arrays of 0/1 (or booleans), one per user.
    The p-value uses the pooled standard error (the null hypothesis says both
    groups share one rate); the confidence interval uses the unpooled standard
    error (it describes the difference we actually observed).
    """
    c = _as_array(control)
    t = _as_array(treatment)
    if not (np.isin(c, (0, 1)).all() and np.isin(t, (0, 1)).all()):
        raise ValueError("Binary metric values must be 0/1 or booleans.")

    n_c, n_t = c.size, t.size
    p_c, p_t = c.mean(), t.mean()
    diff = p_t - p_c

    pooled = (c.sum() + t.sum()) / (n_c + n_t)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    if se_pooled == 0:
        p_value = 1.0
    else:
        z = diff / se_pooled
        p_value = 2 * stats.norm.sf(abs(z))

    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    return MetricResult(
        metric=metric,
        method="Two-proportion z-test",
        control_n=n_c,
        treatment_n=n_t,
        control_mean=float(p_c),
        treatment_mean=float(p_t),
        diff=float(diff),
        ci_low=float(diff - z_crit * se),
        ci_high=float(diff + z_crit * se),
        p_value=float(p_value),
        alpha=alpha,
        is_rate=True,
    )


def welch_ttest(
    control,
    treatment,
    metric: str = "metric",
    alpha: float = 0.05,
) -> MetricResult:
    """Compare means of a continuous metric with Welch's t-test.

    Welch's version does not assume equal variances, which is the safer
    default. With the large samples typical of online experiments the t-test
    is valid even for skewed metrics (central limit theorem), but heavy tails
    make it noisy -- see :func:`bootstrap_mean_diff` for a cross-check.
    """
    c = _as_array(control)
    t = _as_array(treatment)
    n_c, n_t = c.size, t.size
    if n_c < 2 or n_t < 2:
        raise ValueError("Each group needs at least two observations.")

    m_c, m_t = c.mean(), t.mean()
    v_c, v_t = c.var(ddof=1) / n_c, t.var(ddof=1) / n_t
    se = np.sqrt(v_c + v_t)
    diff = m_t - m_c

    if se == 0:
        p_value, half_width = 1.0, 0.0
    else:
        df = (v_c + v_t) ** 2 / (v_c**2 / (n_c - 1) + v_t**2 / (n_t - 1))
        p_value = 2 * stats.t.sf(abs(diff / se), df)
        half_width = stats.t.ppf(1 - alpha / 2, df) * se

    return MetricResult(
        metric=metric,
        method="Welch's t-test",
        control_n=n_c,
        treatment_n=n_t,
        control_mean=float(m_c),
        treatment_mean=float(m_t),
        diff=float(diff),
        ci_low=float(diff - half_width),
        ci_high=float(diff + half_width),
        p_value=float(p_value),
        alpha=alpha,
    )


def bootstrap_mean_diff(
    control,
    treatment,
    metric: str = "metric",
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int | None = 0,
) -> MetricResult:
    """Percentile bootstrap for the difference in means.

    Makes no distributional assumption: it resamples users with replacement
    and looks at how much the difference moves. The p-value is the two-sided
    share of bootstrap differences on the "wrong" side of zero, which is an
    approximation suitable for reporting alongside a parametric test.
    """
    c = _as_array(control)
    t = _as_array(treatment)
    rng = np.random.default_rng(seed)

    # Resample in chunks to keep memory bounded on large experiments.
    diffs = np.empty(n_resamples)
    chunk = max(1, int(2e7 // max(c.size, t.size)))
    for start in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - start)
        mc = c[rng.integers(0, c.size, size=(k, c.size))].mean(axis=1)
        mt = t[rng.integers(0, t.size, size=(k, t.size))].mean(axis=1)
        diffs[start : start + k] = mt - mc

    diff = t.mean() - c.mean()
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    tail = min((diffs <= 0).mean(), (diffs >= 0).mean())
    p_value = min(1.0, 2 * tail)

    return MetricResult(
        metric=metric,
        method=f"Bootstrap ({n_resamples:,} resamples)",
        control_n=c.size,
        treatment_n=t.size,
        control_mean=float(c.mean()),
        treatment_mean=float(t.mean()),
        diff=float(diff),
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=float(p_value),
        alpha=alpha,
    )
