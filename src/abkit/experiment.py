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

from dataclasses import dataclass, field, replace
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
from .multiple import holm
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
    corrected: tuple[str, ...] = ()
    """Secondary metrics whose significance was Holm-corrected as one family."""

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
                    "p_adjusted": r.p_adjusted,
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
    correct_secondary: bool = True,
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

    ``correct_secondary`` applies a Holm correction to the metrics that are
    neither the primary nor a guardrail ("also measured"). The primary is
    pre-registered, so it is tested at plain α; guardrails stay uncorrected on
    purpose, because missing real harm is the costlier mistake there.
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

    secondary = [m for m in results if m != primary and m not in guardrails]
    if correct_secondary and len(secondary) >= 2:
        adjusted = holm([results[m].p_value for m in secondary])
        for m, pa in zip(secondary, adjusted):
            results[m] = replace(results[m], p_adjusted=pa)
    else:
        secondary = []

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
        corrected=tuple(secondary),
    )


# ----------------------------------------------------------------- A/B/n tests


@dataclass
class MultiResult:
    """Several versions, each compared with the same control.

    Each comparison is tested at α / m (Bonferroni, m = number of versions), so
    the chance of crowning a false winner stays at α overall, and every
    confidence interval shown is at the same, stricter level.
    """

    control: str
    arms: dict[str, ExperimentResult]
    srm: SRMResult
    primary: str | None
    alpha: float

    @property
    def m(self) -> int:
        return len(self.arms)

    @property
    def winner(self) -> str | None:
        """The shippable version with the biggest lift on the primary metric."""
        ships = [a for a, r in self.arms.items() if r.decision == Decision.SHIP]
        if not ships or self.primary is None:
            return None
        return max(ships, key=lambda a: self.arms[a].metrics[self.primary].relative_lift)

    @property
    def decision(self) -> str:
        if self.srm.is_mismatch:
            return Decision.INVESTIGATE
        if self.winner is not None:
            return Decision.SHIP
        if all(r.decision == Decision.DONT_SHIP for r in self.arms.values()):
            return Decision.DONT_SHIP
        return Decision.NO_CLEAR_WINNER

    def to_frame(self) -> pd.DataFrame:
        frames = []
        for arm, r in self.arms.items():
            f = r.to_frame()
            f.insert(0, "version", arm)
            frames.append(f)
        return pd.concat(frames, ignore_index=True)


def analyze_multi(
    df: pd.DataFrame,
    group_col: str,
    control: str,
    treatments: list[str] | tuple[str, ...],
    metrics: Mapping[str, MetricType],
    primary: str | None = None,
    guardrails: tuple[str, ...] | list[str] = (),
    expected_ratios: Mapping[str, float] | None = None,
    alpha: float = 0.05,
    srm_alpha: float = DEFAULT_SRM_ALPHA,
    **kwargs,
) -> MultiResult:
    """Analyse an A/B/n test: every version against one control.

    One SRM check covers all groups at once. Each version is then analysed
    with :func:`analyze` at α / m. The overall answer ships the version with
    the biggest lift among those that pass every rule; if none does, it's "no
    clear winner" (or "don't ship" when every version is worse).
    """
    treatments = [str(t) for t in treatments]
    control = str(control)
    if not treatments:
        raise ValueError("Give at least one treatment.")
    groups = df[group_col].astype(str)
    names = [control, *treatments]
    if len(set(names)) != len(names):
        raise ValueError("Control and treatments must all be different groups.")
    for g in names:
        if g not in set(groups.unique()):
            raise ValueError(f"Group '{g}' not found in column '{group_col}'.")
    counts = {g: int((groups == g).sum()) for g in names}
    srm = srm_check(counts, expected_ratios, alpha=srm_alpha)

    m = len(treatments)
    arms: dict[str, ExperimentResult] = {}
    for t in treatments:
        pair = df[groups.isin([control, t])]
        ratios = None
        if expected_ratios is not None:
            total = expected_ratios[control] + expected_ratios[t]
            ratios = {control: expected_ratios[control] / total, t: expected_ratios[t] / total}
        res = analyze(pair, group_col, control, t, metrics, primary=primary, guardrails=guardrails,
                      expected_ratios=ratios, alpha=alpha / m, srm_alpha=srm_alpha, **kwargs)
        res.srm = srm  # the all-groups check is the one that matters
        arms[t] = res
    return MultiResult(control=control, arms=arms, srm=srm, primary=primary, alpha=alpha)
