"""Sample Ratio Mismatch (SRM) check.

If an experiment was designed to split users 50/50 but the observed split is
"too far" from 50/50 to be explained by chance, the randomisation or the
logging is probably broken. Any metric comparison on top of a broken split is
untrustworthy, so this check runs *before* any other analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

# A strict threshold is the industry convention for SRM: the check runs on every
# experiment, and a false alarm is cheap compared to trusting a broken split.
DEFAULT_SRM_ALPHA = 0.001
# Between the two thresholds we do not block the analysis but tell the reader
# the split is unusually lopsided and worth a look.
DEFAULT_SRM_WARN = 0.01


@dataclass(frozen=True)
class SRMResult:
    """Outcome of a sample ratio mismatch check."""

    groups: tuple[str, ...]
    observed: tuple[int, ...]
    expected: tuple[float, ...]
    expected_ratios: tuple[float, ...]
    chi2: float
    p_value: float
    alpha: float
    warn_alpha: float = DEFAULT_SRM_WARN

    @property
    def status(self) -> str:
        """``"mismatch"``, ``"warning"`` or ``"ok"``."""
        if self.p_value < self.alpha:
            return "mismatch"
        if self.p_value < self.warn_alpha:
            return "warning"
        return "ok"

    @property
    def is_mismatch(self) -> bool:
        return self.p_value < self.alpha

    @property
    def observed_ratios(self) -> tuple[float, ...]:
        total = sum(self.observed)
        return tuple(n / total for n in self.observed)

    def summary(self) -> str:
        split = " / ".join(
            f"{g}: {n:,} ({r:.2%})"
            for g, n, r in zip(self.groups, self.observed, self.observed_ratios)
        )
        verdict = self.status.upper()
        return f"SRM {verdict} (p = {self.p_value:.4g}, alpha = {self.alpha}) | {split}"


def srm_check(
    counts: Mapping[str, int] | Sequence[int],
    expected_ratios: Mapping[str, float] | Sequence[float] | None = None,
    alpha: float = DEFAULT_SRM_ALPHA,
    warn_alpha: float = DEFAULT_SRM_WARN,
) -> SRMResult:
    """Run a chi-square goodness-of-fit test on group sizes.

    Parameters
    ----------
    counts:
        Number of units per group, either as ``{"control": 5000, ...}`` or a
        plain sequence.
    expected_ratios:
        Designed allocation. Defaults to an equal split. Values are normalised,
        so ``[1, 1]`` and ``[0.5, 0.5]`` are equivalent.
    alpha:
        Significance threshold for flagging a mismatch.
    warn_alpha:
        Looser threshold below which the split is reported as a warning.
    """
    if isinstance(counts, Mapping):
        groups = tuple(str(g) for g in counts)
        observed = np.array([counts[g] for g in counts], dtype=float)
    else:
        observed = np.asarray(counts, dtype=float)
        groups = tuple(f"group_{i}" for i in range(len(observed)))

    if len(observed) < 2:
        raise ValueError("SRM check needs at least two groups.")
    if np.any(observed < 0):
        raise ValueError("Group counts must be non-negative.")
    if observed.sum() == 0:
        raise ValueError("All group counts are zero.")

    if expected_ratios is None:
        ratios = np.full(len(observed), 1 / len(observed))
    elif isinstance(expected_ratios, Mapping):
        ratios = np.array([expected_ratios[g] for g in groups], dtype=float)
    else:
        ratios = np.asarray(expected_ratios, dtype=float)

    if len(ratios) != len(observed):
        raise ValueError("expected_ratios must have one entry per group.")
    if np.any(ratios <= 0):
        raise ValueError("expected_ratios must be positive.")
    ratios = ratios / ratios.sum()

    expected = ratios * observed.sum()
    chi2, p_value = stats.chisquare(observed, expected)

    return SRMResult(
        groups=groups,
        observed=tuple(int(x) for x in observed),
        expected=tuple(float(x) for x in expected),
        expected_ratios=tuple(float(x) for x in ratios),
        chi2=float(chi2),
        p_value=float(p_value),
        alpha=alpha,
        warn_alpha=max(warn_alpha, alpha),
    )
