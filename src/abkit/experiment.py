"""Run a full experiment analysis from a tidy DataFrame.

One row per experimental unit (usually a user), one column naming the group,
and one column per metric::

    >>> result = analyze(
    ...     df,
    ...     group_col="version",
    ...     control="gate_30",
    ...     treatment="gate_40",
    ...     metrics={"retention_7": "binary", "sum_gamerounds": "continuous"},
    ...     primary="retention_7",
    ... )
    >>> print(result.to_markdown())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import pandas as pd

from .inference import (
    MetricResult,
    MetricType,
    bootstrap_mean_diff,
    two_proportion_ztest,
    welch_ttest,
)
from .bayes import BayesResult, beta_binomial, normal_means
from .cuped import CupedResult, cuped_test
from .srm import DEFAULT_SRM_ALPHA, SRMResult, srm_check


class Decision:
    SHIP = "ship"
    DONT_SHIP = "dont_ship"
    NO_CLEAR_WINNER = "no_clear_winner"
    INVESTIGATE = "investigate"


@dataclass
class ExperimentResult:
    control: str
    treatment: str
    srm: SRMResult
    metrics: dict[str, MetricResult]
    robustness: dict[str, MetricResult] = field(default_factory=dict)
    bayes: dict[str, BayesResult] = field(default_factory=dict)
    cuped: dict[str, CupedResult] = field(default_factory=dict)
    primary: str | None = None
    guardrails: tuple[str, ...] = ()
    alpha: float = 0.05
    min_relative_lift: float = 0.0
    """Smallest relative improvement on the primary metric worth shipping."""

    @property
    def too_small_to_matter(self) -> bool:
        """Primary metric improved significantly, but by less than ``min_relative_lift``."""
        if self.primary is None:
            return False
        p = self.metrics[self.primary]
        return p.is_significant and p.diff > 0 and p.relative_lift < self.min_relative_lift

    @property
    def decision(self) -> str:
        if self.srm.is_mismatch:
            return Decision.INVESTIGATE

        harmed = [
            g for g in self.guardrails
            if self.metrics[g].is_significant and self.metrics[g].diff < 0
        ]
        if harmed:
            return Decision.DONT_SHIP

        if self.primary is None:
            return Decision.NO_CLEAR_WINNER
        p = self.metrics[self.primary]
        if not p.is_significant or self.too_small_to_matter:
            return Decision.NO_CLEAR_WINNER
        return Decision.SHIP if p.diff > 0 else Decision.DONT_SHIP

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for r in list(self.metrics.values()) + list(self.robustness.values()):
            rows.append(
                {
                    "metric": r.metric,
                    "method": r.method,
                    "control_mean": r.control_mean,
                    "treatment_mean": r.treatment_mean,
                    "diff": r.diff,
                    "relative_lift": r.relative_lift,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                    "p_value": r.p_value,
                    "significant": r.is_significant,
                }
            )
        return pd.DataFrame(rows)

    def to_markdown(self) -> str:
        from .report import render_markdown

        return render_markdown(self)


def analyze(
    df: pd.DataFrame,
    group_col: str,
    control: str,
    treatment: str,
    metrics: Mapping[str, MetricType],
    primary: str | None = None,
    guardrails: tuple[str, ...] | list[str] = (),
    expected_ratios: Mapping[str, float] | None = None,
    alpha: float = 0.05,
    srm_alpha: float = DEFAULT_SRM_ALPHA,
    bootstrap: bool = True,
    bayesian: bool = True,
    covariates: list[str] | None = None,
    min_relative_lift: float = 0.0,
    seed: int | None = 0,
) -> ExperimentResult:
    """Analyse a two-group experiment.

    Steps, in order:

    1. **SRM check** on group sizes. If it fails, results are still computed
       but the decision becomes "investigate".
    2. **Per-metric test**: two-proportion z-test for ``binary`` metrics,
       Welch's t-test for ``continuous`` metrics.
    3. **CUPED** (optional, when ``covariates`` are given): pre-experiment
       columns are used to strip predictable noise from every metric. The
       adjusted result replaces the plain one for the decision, and the plain
       one is kept for comparison.
    4. **Robustness check** (optional): a bootstrap CI for each continuous
       metric, because skewed metrics like revenue or session counts are where
       the t-test is most likely to mislead.
    5. **Bayesian view** (optional): probability the treatment is better and
       the expected loss of each choice. Reported alongside, not used for the
       decision, so the decision rule stays the one fixed before the test.

    ``min_relative_lift`` sets the smallest improvement worth shipping (0.02 =
    2%). With huge samples, tiny effects become "significant"; this keeps a
    real-but-trivial win from being reported as "ship".
    """
    covariates = list(covariates or [])
    for col in [group_col, *metrics, *covariates]:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in data.")
    if primary is not None and primary not in metrics:
        raise ValueError("primary must be one of the metrics.")
    for g in guardrails:
        if g not in metrics:
            raise ValueError(f"Guardrail '{g}' must be one of the metrics.")

    groups = df[group_col].astype(str)
    control, treatment = str(control), str(treatment)
    observed = set(groups.unique())
    for g in (control, treatment):
        if g not in observed:
            raise ValueError(f"Group '{g}' not found in column '{group_col}'.")
    extra = observed - {control, treatment}
    if extra:
        raise ValueError(
            f"Unexpected groups {sorted(extra)}; filter the data to two groups first."
        )

    counts = {control: int((groups == control).sum()), treatment: int((groups == treatment).sum())}
    srm = srm_check(counts, expected_ratios, alpha=srm_alpha)

    c_df, t_df = df[groups == control], df[groups == treatment]
    results: dict[str, MetricResult] = {}
    robustness: dict[str, MetricResult] = {}
    bayes: dict[str, BayesResult] = {}
    cuped: dict[str, CupedResult] = {}

    for name, kind in metrics.items():
        c, t = c_df[name].astype(float), t_df[name].astype(float)
        if kind == "binary":
            results[name] = two_proportion_ztest(c, t, metric=name, alpha=alpha)
        elif kind == "continuous":
            results[name] = welch_ttest(c, t, metric=name, alpha=alpha)
            if bootstrap:
                robustness[name] = bootstrap_mean_diff(c, t, metric=name, alpha=alpha, seed=seed)
        else:
            raise ValueError(f"Unknown metric type '{kind}' for '{name}'.")

        if bayesian:
            fn = beta_binomial if kind == "binary" else normal_means
            bayes[name] = fn(c, t, metric=name, seed=seed)

        if covariates:
            cuped[name] = cuped_test(
                df, group_col, control, treatment, name, covariates,
                alpha=alpha, is_rate=(kind == "binary"),
            )
            results[name] = cuped[name].adjusted

    return ExperimentResult(
        control=control,
        treatment=treatment,
        srm=srm,
        metrics=results,
        robustness=robustness,
        bayes=bayes,
        cuped=cuped,
        primary=primary,
        guardrails=tuple(guardrails),
        alpha=alpha,
        min_relative_lift=min_relative_lift,
    )
