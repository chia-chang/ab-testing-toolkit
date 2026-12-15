# Design decisions

Every default in abkit is a judgment call. This page records what was chosen and why.

## Analysis order

**SRM runs first, and a failure overrides every metric.** If the split is broken, the
two groups are no longer comparable, and a "significant" result may just reflect who
got dropped. No metric result is worth more than the validity of the comparison.

**One primary metric drives the decision; guardrails can only veto.** Testing many
metrics and shipping on whichever is significant inflates false positives. Naming one
metric up front keeps the 5% error rate honest. Guardrails exist because a win on the
primary metric should not hide damage elsewhere.

**The Bayesian view is reported but does not change the decision.** Two decision rules
would let the analyst pick whichever agrees with them after seeing the data. The
Bayesian numbers are there because "93% chance it's better" is easier to act on than a
p-value, not as a second chance to pass.

## Thresholds

| Setting | Default | Why |
|---|---|---|
| Significance α | 0.05 | Industry convention; adjustable for high-risk changes. |
| SRM alarm | p < 0.001 | SRM runs on every experiment, so a looser threshold would cry wolf often. This matches common industry practice. |
| SRM warning | p < 0.01 | A lopsided-but-not-alarming split is worth a human look without blocking the analysis. |
| Bayesian prior | Flat, Beta(1, 1) | With thousands of users the data dominates any reasonable prior, and a flat prior can't be accused of tilting the result. |

## Methods

**Welch's t-test, not Student's.** Welch's does not assume equal variances. When the
variances happen to be equal it loses almost nothing, so it is the safer default.

**Pooled standard error for the p-value, unpooled for the confidence interval.** The
p-value asks "what if the rates were equal?", so it uses one shared rate. The interval
describes the difference we actually saw, so it uses each group's own rate.

**Bootstrap only for continuous metrics.** Skewed metrics like spend or session counts
are where the t-test's assumptions are weakest. For 0/1 metrics with large samples, the
z-test is already accurate, so a bootstrap would add run time and no information.

**CUPED coefficients are fitted on both groups pooled, ignoring group labels.** Fitting
separately per group could let the treatment leak into the adjustment. Pooled fitting
on pre-experiment data keeps the effect estimate unbiased (verified by simulation in
the tests).

**CUPED results replace the plain results for the decision, with the plain result kept
alongside.** If the analyst chooses covariates before the test, CUPED is simply a more
precise measurement of the same effect. Showing both makes the gain visible and lets a
reader check nothing odd happened.

**Expected loss, not just probability of being better.** "60% chance it's better" sounds
risky, but if the downside is tiny it may still be a safe bet. Expected loss captures
how much is at stake, not only who is likely to win.

## Testing philosophy

Statistical code can return plausible numbers while being wrong. So besides matching
SciPy and hand calculations, the tests check that each method keeps its promises under
simulation: about 5% false positives when nothing changed, the expected power when
something did, and no bias from CUPED.
