import numpy as np
import pytest
from scipy import stats

from abkit import bootstrap_mean_diff, two_proportion_ztest, welch_ttest


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_ztest_matches_hand_calculation():
    c = np.r_[np.ones(200), np.zeros(800)]   # 20%
    t = np.r_[np.ones(250), np.zeros(750)]   # 25%
    r = two_proportion_ztest(c, t)
    pooled = 450 / 2000
    z = 0.05 / np.sqrt(pooled * (1 - pooled) * (2 / 1000))
    assert r.diff == pytest.approx(0.05)
    assert r.p_value == pytest.approx(2 * stats.norm.sf(z))
    assert r.relative_lift == pytest.approx(0.25)
    assert r.ci_low < 0.05 < r.ci_high


def test_ztest_rejects_non_binary():
    with pytest.raises(ValueError):
        two_proportion_ztest([0, 1, 2], [0, 1, 1])


def test_welch_matches_scipy(rng):
    c = rng.exponential(10, 3_000)
    t = rng.exponential(11, 2_500)
    r = welch_ttest(c, t)
    ref = stats.ttest_ind(t, c, equal_var=False)
    assert r.p_value == pytest.approx(ref.pvalue)
    ci = ref.confidence_interval(0.95)
    assert (r.ci_low, r.ci_high) == pytest.approx((ci.low, ci.high))


def test_bootstrap_agrees_with_ttest_on_normal_data(rng):
    c = rng.normal(100, 15, 4_000)
    t = rng.normal(102, 15, 4_000)
    b = bootstrap_mean_diff(c, t, n_resamples=2_000)
    w = welch_ttest(c, t)
    assert b.ci_low == pytest.approx(w.ci_low, abs=0.3)
    assert b.ci_high == pytest.approx(w.ci_high, abs=0.3)


def test_missing_values_are_dropped():
    r = welch_ttest([1.0, 2.0, np.nan, 3.0], [2.0, 3.0, 4.0])
    assert r.control_n == 3


@pytest.mark.parametrize("test_fn,draw", [
    (two_proportion_ztest, lambda rng: rng.binomial(1, 0.1, 2_000)),
    (welch_ttest, lambda rng: rng.lognormal(0, 1, 2_000)),
])
def test_aa_false_positive_rate_is_about_alpha(test_fn, draw):
    """In an A/A test (no real difference) we should be 'significant' ~5% of the time."""
    rng = np.random.default_rng(7)
    n_sims = 2_000
    hits = sum(test_fn(draw(rng), draw(rng)).is_significant for _ in range(n_sims))
    assert hits / n_sims == pytest.approx(0.05, abs=0.015)


def test_power_detects_real_effect():
    rng = np.random.default_rng(3)
    n_sims = 300
    hits = sum(
        two_proportion_ztest(rng.binomial(1, 0.10, 20_000), rng.binomial(1, 0.11, 20_000)).is_significant
        for _ in range(n_sims)
    )
    # Theoretical power for this setup is ~0.92.
    assert hits / n_sims > 0.85
