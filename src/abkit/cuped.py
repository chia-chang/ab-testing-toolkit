"""CUPED: Controlled-experiment Using Pre-Experiment Data.

Some of the noise in a metric has nothing to do with the experiment: heavy
users were always going to spend more than light users. If we know how much
each user spent *before* the experiment, we can subtract the part of their
behaviour that was predictable in advance. What remains is less noisy, so the
same experiment can detect smaller effects, or reach a decision with fewer
users.

Because the covariates are measured before randomisation, they cannot be
affected by the treatment, so the adjustment removes noise without biasing the
estimated effect. (Deng, Xu, Kohavi & Walker, 2013.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .inference import MetricResult, two_proportion_ztest, welch_ttest


@dataclass(frozen=True)
class CupedResult:
    adjusted: MetricResult
    unadjusted: MetricResult
    covariates: tuple[str, ...]
    variance_reduction: float
    """Share of the metric's variance explained (and removed) by the covariates."""

    @property
    def sample_size_multiplier(self) -> float:
        """How many times more users the unadjusted test would need for the same precision."""
        return 1 / (1 - self.variance_reduction) if self.variance_reduction < 1 else float("inf")


def _design_matrix(covariates: pd.DataFrame) -> np.ndarray:
    X = pd.get_dummies(covariates, drop_first=True).astype(float).to_numpy()
    return X - X.mean(axis=0)


def cuped_adjust(y: np.ndarray, covariates: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Return CUPED-adjusted outcomes and the share of variance removed.

    ``y`` holds the outcome for *all* users (both groups pooled), and
    ``covariates`` their pre-experiment data. The adjustment coefficients are
    fitted on the pooled data, ignoring group labels, which keeps the
    treatment effect estimate unbiased.

    With one covariate this is the classic ``y - theta * (x - mean(x))`` with
    ``theta = cov(x, y) / var(x)``; with several it is the multivariate
    regression version of the same idea.
    """
    y = np.asarray(y, dtype=float)
    X = _design_matrix(covariates)
    if X.shape[1] == 0:
        return y.copy(), 0.0
    theta, *_ = np.linalg.lstsq(X, y - y.mean(), rcond=None)
    y_adj = y - X @ theta
    var_y = y.var()
    reduction = 0.0 if var_y == 0 else max(0.0, 1 - y_adj.var() / var_y)
    return y_adj, float(reduction)


def cuped_test(
    df: pd.DataFrame,
    group_col: str,
    control: str,
    treatment: str,
    metric: str,
    covariates: list[str],
    alpha: float = 0.05,
    is_rate: bool = False,
) -> CupedResult:
    """Compare two groups on a metric, with and without CUPED adjustment."""
    groups = df[group_col].astype(str)
    sub = df[groups.isin([control, treatment])].dropna(subset=[metric, *covariates])
    is_t = sub[group_col].astype(str).to_numpy() == treatment
    y = sub[metric].astype(float).to_numpy()

    y_adj, reduction = cuped_adjust(y, sub[covariates])

    if is_rate:
        raw = two_proportion_ztest(y[~is_t], y[is_t], metric=metric, alpha=alpha)
    else:
        raw = welch_ttest(y[~is_t], y[is_t], metric=metric, alpha=alpha)
    adj = welch_ttest(y_adj[~is_t], y_adj[is_t], metric=metric, alpha=alpha)
    # Report group means on the original scale; only the difference and its
    # uncertainty come from the adjusted values.
    adj = MetricResult(
        metric=metric,
        method="CUPED + Welch's t-test",
        control_n=adj.control_n,
        treatment_n=adj.treatment_n,
        control_mean=raw.control_mean,
        treatment_mean=raw.treatment_mean,
        diff=adj.diff,
        ci_low=adj.ci_low,
        ci_high=adj.ci_high,
        p_value=adj.p_value,
        alpha=alpha,
        is_rate=is_rate,
    )
    return CupedResult(adjusted=adj, unadjusted=raw, covariates=tuple(covariates), variance_reduction=reduction)
