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

## Planning a test

- **Pooled-variance formula for two proportions**, with any split between the versions. It gives
  the textbook answer (10% → 11%, α = 0.05, power 80%: 14,751 per group), and a simulation in the
  tests confirms the promised power.
- **Days are counted for the slower group.** With an uneven split the smaller group takes longest
  to fill, so the plan waits for it.
- **Round up to full weeks, at least 7 days.** People behave differently on weekends; a test that
  stops on a Wednesday over-samples some weekdays.
- **Relative change and percentage points side by side.** "+10%" on a 10% rate means 11%, not 20%;
  the planner always shows both so the two can't be confused.
- **A fixed-length plan, with the stopping rule written down.** Peeking every day and stopping at
  the first good-looking result inflates false wins. Safe early stopping needs sequential testing,
  which is on the roadmap.

## Smallest improvement worth shipping

Off by default (0%). When set, a significant win smaller than it reads "Not worth shipping". With
a big enough sample, tiny changes become statistically real; whether they're worth the cost is a
business question, so the user sets the bar before reading the result.

## Multiple comparisons

- **Secondary metrics: Holm.** Uniformly more powerful than Bonferroni and just as safe. Applied
  only to "also measured" metrics: the primary is pre-registered, and guardrails are deliberately
  left uncorrected, because a correction would make real harm easier to miss.
- **Several versions: Bonferroni at α / m.** Holm would be slightly more powerful, but Bonferroni
  gives confidence intervals at one clear level that agree with the significance calls, which
  matters more for a reader than the last bit of power.
- **One SRM check for all groups.** A broken split in any arm makes the whole test suspect.

## Accessibility

- White text on the answer cards uses darker shades of the same muted hues so every pair passes
  WCAG AA (at least 4.5:1). Secondary grey text was darkened to pass on both backgrounds.
- Decorative icons are hidden from screen readers; the "how sure" ring has a text label; good and
  bad are always shown with an icon and a word as well as a colour.
- Invalid inputs are outlined, explained right under the box, and announced (`role="alert"`).
