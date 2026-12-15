"""abkit: a small, honest experiment analysis engine."""

from .experiment import Decision, ExperimentResult, analyze
from .inference import MetricResult, bootstrap_mean_diff, two_proportion_ztest, welch_ttest
from .report import render_markdown
from .srm import SRMResult, srm_check

__all__ = [
    "Decision",
    "ExperimentResult",
    "MetricResult",
    "SRMResult",
    "analyze",
    "bootstrap_mean_diff",
    "render_markdown",
    "srm_check",
    "two_proportion_ztest",
    "welch_ttest",
]

__version__ = "0.1.0"
