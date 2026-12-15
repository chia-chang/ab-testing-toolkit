# Experiment report: gate_40 vs gate_30

> **Decision: ❌ Don't ship: the treatment makes things worse.**

## 1. Is the traffic split healthy? (SRM check)

Observed split: gate_30: 44,700 users (49.56%, expected 50%), gate_40: 45,489 users (50.44%, expected 50%).

**Borderline.** The split is a little more uneven than chance usually produces (p = 0.0086), but not past the strict alarm threshold (p < 0.001). Results below are reported as normal, but it is worth checking how users were assigned and logged.

## 2. What happened to each metric?

- **retention_7** is 4.3% lower in the treatment (19.02% → 18.20%). A gap this large would rarely happen by chance (p = 0.0016); the true effect is plausibly between -7.0% and -1.6%. *(primary metric)*
- **retention_1** moved 1.3% lower (44.82% → 44.23%), but that is within normal noise (p = 0.0744). The true effect could be anywhere between -2.8% and +0.1%, including zero. *(guardrail)*
- **sum_gamerounds** moved 2.2% lower (52.5 → 51.3), but that is within normal noise (p = 0.3759). The true effect could be anywhere between -7.1% and +2.7%, including zero.

## 3. Robustness check

- **sum_gamerounds**: a bootstrap (no distribution assumptions) gives a 95% CI of [-4.17, +1.03] vs the t-test's [-3.72, +1.4]. Both methods agree.

## 4. Bayesian view: how likely is the treatment to be better?

- **retention_7**: 0.1% chance the treatment is better. Expected loss if we ship it: 0.82 pp; if we keep the control: 0.00 pp.
- **retention_1**: 3.7% chance the treatment is better. Expected loss if we ship it: 0.60 pp; if we keep the control: 0.00 pp.
- **sum_gamerounds**: 18.7% chance the treatment is better. Expected loss if we ship it: 1.29; if we keep the control: 0.136.

*Expected loss is the average amount we'd give up across all plausible outcomes, counting zero whenever the choice turns out right. A choice with a tiny expected loss is a safe bet even if the result isn't significant.*

*This view is reported for intuition and is not used for the decision, so the decision rule stays the one fixed before the experiment.*

## Details

| Metric | Method | Control | Treatment | Difference | Relative lift | 95% CI (diff) | p-value |
|---|---|---|---|---|---|---|---|
| retention_7 | Two-proportion z-test | 19.02% | 18.20% | -0.82 pp | -4.31% | [-1.33 pp, -0.31 pp] | 0.0016 |
| retention_1 | Two-proportion z-test | 44.82% | 44.23% | -0.59 pp | -1.32% | [-1.24 pp, +0.06 pp] | 0.0744 |
| sum_gamerounds | Welch's t-test | 52.5 | 51.3 | -1.16 | -2.21% | [-3.72, +1.4] | 0.3759 |
| sum_gamerounds | Bootstrap (2,000 resamples) | 52.5 | 51.3 | -1.16 | -2.21% | [-4.17, +1.03] | 0.3960 |

*Significance level α = 0.05. Relative-lift intervals treat the control mean as fixed, which is accurate for large samples. Testing several metrics raises the odds that one looks significant by chance, so base the decision on the pre-registered primary metric.*
