# abkit: an A/B test analysis engine that checks before it concludes

[![tests](https://github.com/chia-chang/ab-testing-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/chia-chang/ab-testing-toolkit/actions/workflows/tests.yml)

Most A/B test analyses jump straight to "is the p-value below 0.05?". In practice
the expensive mistakes happen earlier: a broken traffic split, a metric dominated
by one outlier, or a decision based on whichever of ten metrics happened to look good.

**abkit** analyses an experiment the way a careful analyst would, in order:

1. **Trust check.** Is the traffic split what we designed? (Sample Ratio Mismatch test)
2. **Measure.** How much did each metric move, with a confidence interval, not just a p-value?
3. **Stress-test.** Does the answer survive a method with fewer assumptions? (bootstrap)
4. **Decide.** Turn it into a plain-language recommendation: ship, don't ship, no clear winner, or investigate.

Give it a table with one row per user and get back a report a product manager can read.

## Quick start

```bash
pip install -e ".[dev]"
python scripts/fetch_cookie_cats.py   # downloads the demo dataset
python examples/cookie_cats.py        # writes docs/cookie_cats_report.md
```

```python
import pandas as pd
from abkit import analyze

df = pd.read_csv("data/cookie_cats.csv")
result = analyze(
    df,
    group_col="version",
    control="gate_30",
    treatment="gate_40",
    metrics={"retention_7": "binary", "retention_1": "binary", "sum_gamerounds": "continuous"},
    primary="retention_7",          # the one metric the decision is based on
    guardrails=["retention_1"],     # metrics that must not get worse
)
print(result.decision)        # "dont_ship"
print(result.to_markdown())   # full plain-language report
result.to_frame()             # tidy table of every test
```

## Case study: Cookie Cats

Cookie Cats is a mobile puzzle game. Players eventually hit a *gate* where they must wait or pay
to keep playing. The team tested moving the first gate from level 30 to level 40
across 90,189 new players. Would a later gate keep players around longer?

**abkit's verdict: don't ship.** ([full report](docs/cookie_cats_report.md))

| Metric | Gate 30 (control) | Gate 40 | Change | 95% CI | p-value |
|---|---|---|---|---|---|
| **7-day retention** (primary) | 19.02% | 18.20% | -0.82 pp (-4.3%) | [-1.33, -0.31] pp | 0.002 |
| 1-day retention (guardrail) | 44.82% | 44.23% | -0.59 pp (-1.3%) | [-1.24, +0.06] pp | 0.074 |
| Game rounds, first 14 days | 52.5 | 51.3 | -1.16 (-2.2%) | [-3.72, +1.40] | 0.376 |

What the tool surfaces that a quick analysis would miss:

- **The split is borderline.** 44,700 vs 45,489 players is more lopsided than a fair
  coin usually produces (SRM p = 0.009). It is not past the strict alarm threshold
  (p < 0.001), so abkit reports the results, but it flags the split as worth checking
  rather than silently assuming it is fine.
- **One player distorts the rounds metric.** A single control player logged 49,854
  rounds (the next highest is 2,961), which makes the control group's standard deviation 2.5x the treatment group's.
  The bootstrap and t-test intervals differ for this reason. Both still agree there
  is no detectable effect, so the conclusion holds.
- **The decision rests on one pre-chosen metric.** Looking at three metrics raises the
  chance one looks significant by luck, so abkit decides on the primary metric and uses
  the others as guardrails and context.

Takeaway in plain words: moving the gate later made about 4 in every 100 players who
would have come back after a week *not* come back. A common explanation
(a hypothesis, not something this data proves) is that the gate acts as a forced break,
and players who pause earlier stay interested longer.

## What's inside

| Module | What it does |
|---|---|
| [`srm.py`](src/abkit/srm.py) | Chi-square Sample Ratio Mismatch check, any number of groups and any designed split, with "ok / warning / mismatch" levels |
| [`inference.py`](src/abkit/inference.py) | Two-proportion z-test, Welch's t-test, and percentile bootstrap, all returning one common result type |
| [`experiment.py`](src/abkit/experiment.py) | `analyze()`: validation, SRM, per-metric tests, robustness checks, and the decision rule |
| [`report.py`](src/abkit/report.py) | Plain-language Markdown report |

### How the decision is made

| Situation | Decision |
|---|---|
| Traffic split fails the SRM check | ⚠️ Investigate: no metric can be trusted |
| A guardrail metric got significantly worse | ❌ Don't ship |
| Primary metric significantly better | ✅ Ship |
| Primary metric significantly worse | ❌ Don't ship |
| Otherwise | ➖ No clear winner |

### The statistics are tested, not just written

The test suite checks the methods against known answers and against their own promises:

- Results match SciPy and hand calculations.
- **A/A simulations**: across 2,000 fake experiments with no real difference, each test
  calls a "winner" about 5% of the time, exactly what α = 0.05 promises.
  The SRM check's false alarm rate is verified the same way.
- **Power simulation**: a real 10% → 11% lift with 20,000 users per group is detected
  over 85% of the time, in line with theory.

```bash
pytest -q
```

## Roadmap

- [x] SRM check, frequentist tests, bootstrap, decision report
- [x] Cookie Cats demo
- [ ] Bayesian view: "probability the treatment is better" and expected loss
- [ ] CUPED: use pre-experiment data to reduce noise and reach a decision with fewer users
- [ ] Sequential testing: check results every day without inflating false positives
- [ ] Interactive web app: upload a CSV, get the report
- [ ] More demos (Criteo uplift, Hillstrom email campaign)
- [ ] A real A/B test on my own portfolio site, analysed with this tool

## License

MIT
