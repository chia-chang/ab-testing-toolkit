"""abkit: a small, honest experiment analysis engine."""

from .experiment import Decision, ExperimentResult, MultiResult, analyze, analyze_multi
from .multiple import bonferroni, holm
from .inference import MetricResult, bootstrap_mean_diff, two_proportion_ztest, welch_ttest
from .report import render_markdown
from .bayes import BayesResult, beta_binomial, normal_means
from .cuped import CupedResult, cuped_adjust, cuped_test
from .srm import SRMResult, srm_check
from .planning import SamplePlan, detectable_lift, sample_size_mean, sample_size_proportion

__all__ = [
    "MultiResult",
    "analyze_multi",
    "bonferroni",
    "holm",
    "SamplePlan",
    "detectable_lift",
    "sample_size_mean",
    "sample_size_proportion",
    "BayesResult",
    "CupedResult",
    "Decision",
    "ExperimentResult",
    "MetricResult",
    "SRMResult",
    "analyze",
    "beta_binomial",
    "bootstrap_mean_diff",
    "cuped_adjust",
    "cuped_test",
    "normal_means",
    "render_markdown",
    "srm_check",
    "two_proportion_ztest",
    "welch_ttest",
]

__version__ = "0.3.0"
