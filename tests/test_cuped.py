import numpy as np
import pandas as pd
import pytest

from abkit import analyze
from abkit.cuped import cuped_adjust, cuped_test


def simulate(n, lift, rho, rng):
    """Outcome correlated with a pre-period covariate at roughly ``rho``."""
    x = rng.normal(0, 1, 2 * n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(0, 1, 2 * n)
    group = np.repeat(["A", "B"], n)
    y = y + np.where(group == "B", lift, 0.0)
    return pd.DataFrame({"group": group, "x": x, "y": y})


def test_variance_reduction_is_rho_squared():
    rng = np.random.default_rng(0)
    df = simulate(20_000, 0.0, 0.7, rng)
    _, red = cuped_adjust(df["y"].to_numpy(), df[["x"]])
    assert red == pytest.approx(0.49, abs=0.02)


def test_useless_covariate_changes_nothing():
    rng = np.random.default_rng(1)
    df = simulate(20_000, 0.0, 0.0, rng)
    _, red = cuped_adjust(df["y"].to_numpy(), df[["x"]])
    assert red < 0.001


def test_cuped_is_unbiased_and_tighter():
    rng = np.random.default_rng(2)
    raw, adj = [], []
    for _ in range(300):
        r = cuped_test(simulate(2_000, 0.1, 0.8, rng), "group", "A", "B", "y", ["x"])
        raw.append(r.unadjusted.diff)
        adj.append(r.adjusted.diff)
    assert np.mean(adj) == pytest.approx(0.1, abs=0.01)      # no bias
    assert np.std(adj) < 0.7 * np.std(raw)                   # less noise


def test_cuped_keeps_false_positive_rate():
    rng = np.random.default_rng(3)
    n_sims = 1_000
    hits = sum(
        cuped_test(simulate(1_000, 0.0, 0.8, rng), "group", "A", "B", "y", ["x"]).adjusted.is_significant
        for _ in range(n_sims)
    )
    assert hits / n_sims == pytest.approx(0.05, abs=0.02)


def test_categorical_covariates_are_supported():
    rng = np.random.default_rng(4)
    df = simulate(5_000, 0.0, 0.0, rng)
    df["segment"] = rng.choice(["a", "b", "c"], len(df))
    df["y"] += df["segment"].map({"a": 0.0, "b": 1.0, "c": 2.0})
    _, red = cuped_adjust(df["y"].to_numpy(), df[["segment"]])
    assert red > 0.3


def test_analyze_uses_cuped_result_for_decision():
    rng = np.random.default_rng(5)
    df = simulate(5_000, 0.05, 0.9, rng)
    res = analyze(df, "group", "A", "B", {"y": "continuous"}, primary="y", covariates=["x"], bootstrap=False)
    assert res.metrics["y"].method.startswith("CUPED")
    assert res.cuped["y"].unadjusted.ci_high - res.cuped["y"].unadjusted.ci_low > \
        res.metrics["y"].ci_high - res.metrics["y"].ci_low
    assert "CUPED" in res.to_markdown()
