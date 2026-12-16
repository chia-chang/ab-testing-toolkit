# abkit: an A/B test analysis engine that checks before it concludes

[![tests](https://github.com/chia-chang/ab-testing-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/chia-chang/ab-testing-toolkit/actions/workflows/tests.yml)

Most A/B test analyses jump straight to "is the p-value below 0.05?". In practice
the expensive mistakes happen earlier: a broken traffic split, a metric dominated
by one outlier, or a decision based on whichever of ten metrics happened to look good.

**abkit** analyses an experiment the way a careful analyst would, in order:

1. **Trust check.** Is the traffic split what we designed? (Sample Ratio Mismatch test)
2. **Measure.** How much did each metric move, with a confidence interval, not just a p-value?
3. **Sharpen.** Use what we knew about users *before* the test to strip out noise. (CUPED)
4. **Stress-test.** Does the answer survive a method with fewer assumptions? (bootstrap)
5. **Translate.** "There's a 97% chance the new version is better, and here's the risk if it isn't." (Bayesian view)
6. **Decide.** Turn it into a plain-language recommendation: ship, don't ship, no clear winner, or investigate.

Give it a table with one row per user and get back a report a product manager can read.

![The abkit web app analysing the Cookie Cats experiment](docs/img/app_overview.png)

## Web app

**Try it live:** https://ab-testing-toolkit-tqnrrrosz6h9xskazpknys.streamlit.app/

Built for someone who has never run an A/B test. The home page asks one question, *what do
you want to do?*, and tabs at the top switch between the three answers:

![Home page: plan a test, analyze results, or see an example](docs/img/app_home.png)

**1 · Plan a test (before launch).** *How long should this test run?* Pick a rate (sign-ups)
or an average (spend per person), then enter today's value, the smallest change worth detecting (as a relative % or in percentage points, with a
live translation between the two), daily traffic and the split. If you have pre-test data, a
correlation setting applies CUPED's saving to the plan. The app answers with people per
version and days to run, rounded up to full weeks, plus a table and curve showing how fast the
requirement grows for smaller changes. In reverse, *I have a deadline* tells you the smallest
change your traffic can detect in the days you have. The plan, including a stopping rule,
downloads as a Markdown file.

![Plan mode: how many people and days a test needs](docs/img/app_plan.png)

**2 · Analyze results (after the test).** The page reads top to bottom: the answer first, then
three checks in order (*Was the test fair? → Did it make a real difference? → How sure are
we?*), then every metric old vs new. Confidence intervals, the Bayesian posterior and CUPED sit
in a "Technical details" section for analysts. Ways to bring data in:

- **Upload a CSV**: one row per user. The app guesses which column is the group, skips ID
  columns, and understands `yes`/`no` and `TRUE`/`FALSE` as well as 0/1. No file at hand? Load
  one of the example files with one click.
- **Upload totals**: a CSV where each row is a total (for example one row per day per version)
  is detected and added up automatically.
- **Type in totals**: many analytics tools only report "5,000 users, 450 converted" per version.
  Type those four numbers in and get the same fairness check, significance test and
  Bayesian view (CUPED and bootstrap need per-user data, so they're skipped).

Your own decision rules sit in an optional *Decision rules* panel above the result: the planned split (the fairness check
compares against it), the significance level, metrics that must not get worse, and the
**smallest improvement worth shipping**, so a real but trivial win reads "Not worth shipping".

**3 · Examples.** Two real datasets and two simulations, ready to explore, including a pricing
page tested with three versions at once.

Guard rails built into the page: if the split is broken, steps 2 and 3 are marked "for
reference only" and the Bayesian "how sure" number is hidden instead of sounding confident;
invalid inputs replace the answer with a specific message rather than leaving an old one on screen; every result reminds you to decide once, at the
planned end date; and the page fades while it recalculates, so you never read a stale answer.

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

## Quick start (Python)

```bash
pip install -e ".[dev]"
python examples/cookie_cats.py        # downloads the data, writes docs/cookie_cats_report.md
python examples/hillstrom.py          # downloads the data, writes docs/hillstrom_report.md
python examples/cuped_simulation.py   # CUPED power demo, no download needed
```

```python
from abkit import analyze
from abkit.datasets import load_cookie_cats

df = load_cookie_cats()   # or pd.read_csv("your_experiment.csv")
result = analyze(
    df,
    group_col="version",
    control="gate_30",
    treatment="gate_40",
    metrics={"retention_7": "binary", "retention_1": "binary", "sum_gamerounds": "continuous"},
    primary="retention_7",          # the one metric the decision is based on
    guardrails=["retention_1"],     # metrics that must not get worse
    # covariates=["pre_spend"],     # optional: pre-experiment columns for CUPED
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
- **The Bayesian view says it bluntly.** There is a 0.1% chance the later gate is
  better for 7-day retention. Shipping it would cost an expected 0.82 percentage points.
- **The decision rests on one pre-chosen metric.** Looking at three metrics raises the
  chance one looks significant by luck, so abkit decides on the primary metric and uses
  the others as guardrails and context.

Takeaway in plain words: moving the gate later made about 4 in every 100 players who
would have come back after a week *not* come back. A common explanation
(a hypothesis, not something this data proves) is that the gate acts as a forced break,
and players who pause earlier stay interested longer.

## Case study: CUPED, when it helps and when it doesn't

CUPED (Deng et al., Microsoft, 2013) subtracts the part of each user's behaviour that
was predictable before the test. Less noise means smaller effects become detectable,
or the same answer arrives with fewer users. Two demos show both sides:

**When pre-experiment data is informative** ([`examples/cuped_simulation.py`](examples/cuped_simulation.py)).
A simulated shop where last month's spend predicts this month's. The treatment truly
lifts spend by 2%, with 10,000 customers per group:

| | Without CUPED | With CUPED |
|---|---|---|
| Noise removed | | 59% (worth 2.4x the customers) |
| Real 2% lift detected, across 500 repeated experiments | 47% of the time | **81% of the time** |

**When it isn't** ([Hillstrom email campaign](docs/hillstrom_report.md)). 42,613 retail
customers randomly got a men's merchandise email or nothing. The email clearly works
(conversion 0.57% → 1.25%), but the available pre-campaign data (recency, past spend,
channel, ...) explains under 3% of the variation in visits and almost none in spend,
so CUPED barely changes anything. abkit reports this instead of overselling it:
CUPED is only as good as the covariates you feed it.

## A/B test results in practice

### What the data usually looks like

Results rarely arrive in one tidy shape. These are the five you'll meet most, and how abkit
handles each:

| Shape | Where it comes from | Example | abkit |
|---|---|---|---|
| **One row per person** | Your own database or data warehouse | `user_id, version, bought, spend` | ✅ Upload. Every analysis works, including CUPED and bootstrap |
| **Totals per version** | Email tools, store dashboards, most marketing tools | `old: 5,000 people, 450 bought` | ✅ *I only have totals*: type four numbers |
| **Totals per day (or per segment)** | Analytics exports | `12-01, old, 700 visitors, 61 signups` | ✅ Upload. Rows are detected as totals and added up per version |
| **Event log** | Product analytics tools (one row per click, view, purchase) | `user_id, timestamp, event` | ❌ Aggregate to one row per person first |
| **A platform's own report** | Dedicated A/B testing platforms | "B beats A with 92% probability" | ✅ Copy its totals into *I only have totals* for a second opinion |

Totals are enough for yes/no outcomes: the fairness check, the significance test and the
Bayesian view only need counts. Averages like spend need one row per person, because the
spread between people matters.

### The four answers you can get

| Answer | What it means | How often |
|---|---|---|
| ✅ **Ship** | The new version is better on the main goal, by more than luck explains | The minority. Large companies report that most ideas don't win |
| ❌ **Don't ship** | The new version is worse on the main goal, or it hurt a metric that must not get worse | Common. Many "obvious improvements" backfire |
| ➖ **No clear winner** | Any difference is small enough that luck could explain it | Very common. Often the effect is tiny, or the test was too small to see it |
| ⚠️ **Fix the test first** | The groups got very different numbers of users, so the comparison isn't fair | Rare, but the costliest to miss |

"No clear winner" is not a failure. It means the change didn't matter much, which is useful to
know before investing more in it. A tool that always finds a winner is a tool that's fooling you.

### How abkit decides, and why

The rules are checked in this order, and the first one that applies wins:

| # | If… | Then | Why this rule |
|---|---|---|---|
| 1 | The traffic split fails the SRM check | ⚠️ Fix the test first | A broken split means the groups aren't comparable, so any metric difference could come from *who* ended up in each group rather than from the change. Nothing below can be trusted. |
| 2 | A "must not get worse" metric got significantly worse | ❌ Don't ship | A win on the main goal shouldn't hide damage elsewhere, like more sign-ups but fewer people coming back. |
| 3 | The main goal got significantly better | ✅ Ship | This is the question the test was designed to answer. |
| 4 | The main goal got significantly worse | ❌ Don't ship | Same question, opposite answer. |
| 5 | Anything else | ➖ No clear winner | Without enough evidence, the honest answer is "we can't tell". |

**Several metrics, several versions.** Checking many things makes a chance "win" likely, so:

- Metrics that are neither the main goal nor a guardrail are **Holm-corrected** as one family. The
  main goal is chosen in advance and tested at plain α; guardrails stay uncorrected on purpose,
  because missing real harm is the costlier mistake.
- With **more than one new version** (A/B/n), one fairness check covers every group, and each
  version is compared with the control at α / m (Bonferroni), with confidence intervals at the same
  stricter level. The answer ships the version with the biggest lift among those that pass every
  rule. In the pricing example, *Customer reviews* would look like a win on its own (p = 0.027),
  but not when two versions are tested (each needs p < 0.025).

Optionally, set a **smallest improvement worth shipping** (say 2%). A significant win below it
becomes ➖ "Not worth shipping": with enough users even a 0.1% change is "real", but not every
real change is worth the cost of shipping and maintaining it.

Two choices behind these rules matter most:

- **One main goal, chosen before looking.** Checking ten metrics and shipping on whichever
  looks good makes a false win very likely. Deciding on one pre-chosen metric keeps the 5%
  error rate honest.
- **The Bayesian "how sure are we" number is shown but doesn't decide.** Having two decision
  rules would let you pick whichever agrees with you after seeing the data.

More detail on every default: [design decisions](docs/design-decisions.md).

## What's inside

| Module | What it does |
|---|---|
| [`srm.py`](src/abkit/srm.py) | Chi-square Sample Ratio Mismatch check, any number of groups and any designed split, with "ok / warning / mismatch" levels |
| [`inference.py`](src/abkit/inference.py) | Two-proportion z-test, Welch's t-test, and percentile bootstrap, all returning one common result type |
| [`cuped.py`](src/abkit/cuped.py) | CUPED variance reduction with one or many covariates (numeric or categorical) |
| [`bayes.py`](src/abkit/bayes.py) | Beta-Binomial and normal posteriors: probability of being better, credible interval, expected loss |
| [`experiment.py`](src/abkit/experiment.py) | `analyze()`: validation, SRM, per-metric tests, robustness checks, and the decision rule |
| [`planning.py`](src/abkit/planning.py) | Sample size for conversion rates and averages (any split, CUPED-aware), and the smallest detectable change for a given sample |
| [`multiple.py`](src/abkit/multiple.py) | Holm and Bonferroni corrections; `analyze_multi()` in `experiment.py` uses them for A/B/n tests |
| [`report.py`](src/abkit/report.py) | Plain-language Markdown report |
| [`prep.py`](src/abkit/prep.py) | Clean-up for uploaded files: yes/no text to 1/0, group and ID column detection, totals detection and expansion |
| [`datasets.py`](src/abkit/datasets.py) | Demo data loaders (downloaded on first use) and the CUPED simulation |
| [`app/`](app/) | Interactive web app (Streamlit page plus HTML card components) |

### The statistics are tested, not just written

The test suite checks the methods against known answers and against their own promises:

- Results match SciPy and hand calculations; Bayesian intervals match frequentist ones for large samples, as theory says they should.
- **A/A simulations**: across 2,000 fake experiments with no real difference, each test
  calls a "winner" about 5% of the time, exactly what α = 0.05 promises.
  The SRM check's false alarm rate is verified the same way.
- **Power simulation**: a real 10% → 11% lift with 20,000 users per group is detected
  over 85% of the time, in line with theory.
- **Multiple comparisons**: Holm matches R's `p.adjust`, and with five null metrics it keeps the
  chance of any false win near 5% (uncorrected: over 18%).
- **Planning**: sample sizes match the textbook values (10% → 11% needs 14,751 per group),
  and a simulation confirms a test of that size really catches the lift about 80% of the time.
- **CUPED**: removes exactly the expected share of noise (ρ²), stays unbiased across
  300 simulated experiments, and keeps the false positive rate at 5%.

```bash
pytest -q
```

## Roadmap

- [x] SRM check, frequentist tests, bootstrap, decision report
- [x] Cookie Cats demo
- [x] Bayesian view: probability the treatment is better, and expected loss
- [x] CUPED variance reduction, with a Hillstrom demo and a power simulation
- [x] Interactive web app: upload a CSV or totals, get the report
- [x] Deploy the web app publicly
- [x] Plan mode: sample size, test duration, smallest detectable change, plan export
- [ ] Sequential testing: check results every day without inflating false positives
- [x] More than two versions (A/B/n), with corrections for multiple comparisons
- [ ] One-sided and non-inferiority tests ("at least not worse")
- [x] Plan mode for averages (revenue, time on site) and CUPED, not just conversion rates
- [ ] Share a result as a PDF or a link
- [ ] More demos (Criteo uplift)
- [ ] A real A/B test on my own portfolio site, analysed with this tool

## License

MIT
