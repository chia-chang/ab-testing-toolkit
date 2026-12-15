"""Demo: what CUPED buys you when pre-experiment data is informative.

Simulates an online shop where each customer's spend during the test is
strongly related to their spend in the month before it (heavy buyers stay
heavy buyers). The treatment truly raises spend by 2%.

1. One experiment, analysed with and without CUPED.
2. 500 repeated experiments: how often each method detects the real 2% lift.

    python examples/cuped_simulation.py
"""

import numpy as np
import pandas as pd

from abkit import analyze
from abkit.cuped import cuped_adjust
from abkit.inference import welch_ttest

TRUE_LIFT = 0.02


def simulate(n_per_group: int, rng: np.random.Generator) -> pd.DataFrame:
    n = 2 * n_per_group
    group = np.repeat(["control", "treatment"], n_per_group)
    # Each customer's underlying taste for spending, stable over time.
    habit = rng.lognormal(mean=3.0, sigma=0.6, size=n)
    pre_spend = habit * rng.lognormal(0, 0.3, n)        # month before the test
    spend = habit * rng.lognormal(0, 0.3, n)            # during the test
    spend = spend * np.where(group == "treatment", 1 + TRUE_LIFT, 1.0)
    return pd.DataFrame({"group": group, "pre_spend": pre_spend, "spend": spend})


def main() -> None:
    rng = np.random.default_rng(2026)

    print("=== One experiment, 10,000 customers per group ===\n")
    df = simulate(10_000, rng)
    res = analyze(
        df, "group", "control", "treatment",
        metrics={"spend": "continuous"}, primary="spend",
        covariates=["pre_spend"], bootstrap=False, bayesian=False,
    )
    cr = res.cuped["spend"]
    for label, r in [("Without CUPED", cr.unadjusted), ("With CUPED   ", cr.adjusted)]:
        print(f"{label}: diff = {r.diff:+.2f}, 95% CI [{r.ci_low:+.2f}, {r.ci_high:+.2f}], p = {r.p_value:.4f}")
    print(f"Variance removed: {cr.variance_reduction:.0%} "
          f"(worth {cr.sample_size_multiplier:.1f}x the customers)\n")

    print("=== 500 repeated experiments: how often is the real 2% lift detected? ===\n")
    hits_raw = hits_cuped = 0
    n_sims = 500
    for _ in range(n_sims):
        d = simulate(10_000, rng)
        is_t = (d["group"] == "treatment").to_numpy()
        y = d["spend"].to_numpy()
        y_adj, _ = cuped_adjust(y, d[["pre_spend"]])
        hits_raw += welch_ttest(y[~is_t], y[is_t]).is_significant
        hits_cuped += welch_ttest(y_adj[~is_t], y_adj[is_t]).is_significant
    print(f"Without CUPED: detected in {hits_raw / n_sims:.0%} of experiments")
    print(f"With CUPED:    detected in {hits_cuped / n_sims:.0%} of experiments")


if __name__ == "__main__":
    main()
