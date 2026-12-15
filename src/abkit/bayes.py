"""Bayesian view of an experiment.

The frequentist test answers "if there were no difference, how surprising is
this data?". Stakeholders usually want something more direct:

* "What is the probability the treatment is better?"
* "If we ship it and it is actually worse, how much do we expect to lose?"

This module answers those questions by simulating many plausible values of
each group's true rate (or mean) given the data, and comparing them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .inference import _as_array


@dataclass(frozen=True)
class BayesResult:
    metric: str
    method: str
    prob_treatment_better: float
    diff_mean: float
    cred_low: float
    cred_high: float
    expected_loss_ship: float
    """Average amount lost by shipping the treatment, across all plausible outcomes (zero where it wins)."""
    expected_loss_keep: float
    """Average amount lost by keeping the control, across all plausible outcomes (zero where it wins)."""
    cred_level: float = 0.95


def _summarise(metric, method, draws_c, draws_t, cred_level) -> BayesResult:
    diff = draws_t - draws_c
    tail = (1 - cred_level) / 2
    lo, hi = np.quantile(diff, [tail, 1 - tail])
    return BayesResult(
        metric=metric,
        method=method,
        prob_treatment_better=float((diff > 0).mean()),
        diff_mean=float(diff.mean()),
        cred_low=float(lo),
        cred_high=float(hi),
        expected_loss_ship=float(np.maximum(-diff, 0).mean()),
        expected_loss_keep=float(np.maximum(diff, 0).mean()),
        cred_level=cred_level,
    )


def beta_binomial(
    control,
    treatment,
    metric: str = "metric",
    prior: tuple[float, float] = (1.0, 1.0),
    n_draws: int = 200_000,
    cred_level: float = 0.95,
    seed: int | None = 0,
) -> BayesResult:
    """Bayesian comparison of two conversion rates.

    Each group's true rate gets a Beta posterior. The default ``Beta(1, 1)``
    prior is flat ("every rate from 0% to 100% is equally plausible before we
    see data"), which is a deliberate choice: with thousands of users the data
    overwhelms the prior anyway, and a flat prior cannot be accused of
    tilting the result.
    """
    c = _as_array(control)
    t = _as_array(treatment)
    a0, b0 = prior
    rng = np.random.default_rng(seed)
    draws_c = rng.beta(a0 + c.sum(), b0 + c.size - c.sum(), n_draws)
    draws_t = rng.beta(a0 + t.sum(), b0 + t.size - t.sum(), n_draws)
    return _summarise(metric, f"Beta-Binomial (prior Beta{prior})", draws_c, draws_t, cred_level)


def normal_means(
    control,
    treatment,
    metric: str = "metric",
    n_draws: int = 200_000,
    cred_level: float = 0.95,
    seed: int | None = 0,
) -> BayesResult:
    """Bayesian comparison of two means using a large-sample normal posterior.

    With a flat prior and large samples, each group's mean has a posterior of
    approximately ``Normal(sample mean, standard error)``. This is the same
    approximation the t-test relies on, so the two views stay consistent.
    """
    c = _as_array(control)
    t = _as_array(treatment)
    rng = np.random.default_rng(seed)
    draws_c = rng.normal(c.mean(), c.std(ddof=1) / np.sqrt(c.size), n_draws)
    draws_t = rng.normal(t.mean(), t.std(ddof=1) / np.sqrt(t.size), n_draws)
    return _summarise(metric, "Normal approximation (flat prior)", draws_c, draws_t, cred_level)
