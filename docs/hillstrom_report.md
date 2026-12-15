# Experiment report: Mens E-Mail vs No E-Mail

> **Decision: ✅ Ship it: the treatment wins on the primary metric.**

## 1. Is the traffic split healthy? (SRM check)

Observed split: No E-Mail: 21,306 users (50.00%, expected 50%), Mens E-Mail: 21,307 users (50.00%, expected 50%).

Healthy (p = 0.9961). The split is consistent with the design, so the comparison below is fair.

## 2. What happened to each metric?

- **conversion** is 118.3% higher in the treatment (0.57% → 1.25%). A gap this large would rarely happen by chance (p < 0.0001); the true effect is plausibly between +86.8% and +149.8%. *(primary metric)*
- **visit** is 71.6% higher in the treatment (10.62% → 18.28%). A gap this large would rarely happen by chance (p < 0.0001); the true effect is plausibly between +65.5% and +77.8%.
- **spend** is 117.5% higher in the treatment (0.653 → 1.42). A gap this large would rarely happen by chance (p < 0.0001); the true effect is plausibly between +73.9% and +161.0%.

## 3. Noise reduction with pre-experiment data (CUPED)

Pre-experiment columns used: recency, history, mens, womens, newbie, channel, zip_code. They describe users *before* the test, so they can't be influenced by it; subtracting the part of each metric they predict removes noise without biasing the result.

- **visit**: noise reduced by 2.9%, which is worth about 1.03x the users. The confidence interval narrows from [+7.00 pp, +8.32 pp] to [+6.95 pp, +8.26 pp] (1% narrower); p-value < 0.0001 → < 0.0001.
- **conversion**: noise reduced by 0.2%, which is worth about 1.00x the users. The confidence interval narrows from [+0.50 pp, +0.86 pp] to [+0.50 pp, +0.86 pp] (0% narrower); p-value < 0.0001 → < 0.0001.
- **spend**: noise reduced by 0.1%, which is worth about 1.00x the users. The confidence interval narrows from [+0.485, +1.05] to [+0.482, +1.05] (0% narrower); p-value < 0.0001 → < 0.0001.

*For visit, conversion, spend, the pre-experiment data barely predicts the metric, so CUPED can't help much. CUPED is only as good as the covariates you feed it.*

## 4. Robustness check

- **spend**: a bootstrap (no distribution assumptions) gives a 95% CI of [+0.494, +1.05] vs the t-test's [+0.482, +1.05]. Both methods agree.

## 5. Bayesian view: how likely is the treatment to be better?

- **visit**: 100.0% chance the treatment is better. Expected loss if we ship it: 0.00 pp; if we keep the control: 7.66 pp.
- **conversion**: 100.0% chance the treatment is better. Expected loss if we ship it: 0.00 pp; if we keep the control: 0.68 pp.
- **spend**: 100.0% chance the treatment is better. Expected loss if we ship it: 0; if we keep the control: 0.77.

*Expected loss is the average amount we'd give up across all plausible outcomes, counting zero whenever the choice turns out right. A choice with a tiny expected loss is a safe bet even if the result isn't significant.*

*This view is reported for intuition and is not used for the decision, so the decision rule stays the one fixed before the experiment. It is computed on the unadjusted data.*

## Details

| Metric | Method | Control | Treatment | Difference | Relative lift | 95% CI (diff) | p-value |
|---|---|---|---|---|---|---|---|
| visit | CUPED + Welch's t-test | 10.62% | 18.28% | +7.60 pp | +71.63% | [+6.95 pp, +8.26 pp] | < 0.0001 |
| conversion | CUPED + Welch's t-test | 0.57% | 1.25% | +0.68 pp | +118.27% | [+0.50 pp, +0.86 pp] | < 0.0001 |
| spend | CUPED + Welch's t-test | 0.653 | 1.42 | +0.767 | +117.46% | [+0.482, +1.05] | < 0.0001 |
| spend | Bootstrap (2,000 resamples) | 0.653 | 1.42 | +0.77 | +117.93% | [+0.494, +1.05] | < 0.0001 |

*Significance level α = 0.05. Relative-lift intervals treat the control mean as fixed, which is accurate for large samples. Testing several metrics raises the odds that one looks significant by chance, so base the decision on the pre-registered primary metric.*
