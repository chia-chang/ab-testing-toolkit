import numpy as np
import pytest

from abkit import two_proportion_ztest, welch_ttest
from abkit.bayes import beta_binomial, normal_means


def test_identical_groups_are_a_coin_flip():
    c = np.r_[np.ones(500), np.zeros(4_500)]
    b = beta_binomial(c, c.copy())
    assert b.prob_treatment_better == pytest.approx(0.5, abs=0.01)
    assert b.expected_loss_ship == pytest.approx(b.expected_loss_keep, rel=0.05)


def test_clear_winner_has_high_probability_and_no_risk():
    c = np.r_[np.ones(1_000), np.zeros(9_000)]
    t = np.r_[np.ones(1_300), np.zeros(8_700)]
    b = beta_binomial(c, t)
    assert b.prob_treatment_better > 0.999
    assert b.expected_loss_ship < 1e-5
    assert b.expected_loss_keep == pytest.approx(0.03, abs=0.002)


def test_credible_interval_matches_confidence_interval_for_large_samples():
    rng = np.random.default_rng(0)
    c, t = rng.binomial(1, 0.20, 50_000), rng.binomial(1, 0.21, 50_000)
    b, f = beta_binomial(c, t), two_proportion_ztest(c, t)
    assert b.cred_low == pytest.approx(f.ci_low, abs=5e-4)
    assert b.cred_high == pytest.approx(f.ci_high, abs=5e-4)


def test_normal_means_matches_ttest():
    rng = np.random.default_rng(1)
    c, t = rng.exponential(10, 20_000), rng.exponential(10.2, 20_000)
    b, f = normal_means(c, t), welch_ttest(c, t)
    assert b.diff_mean == pytest.approx(f.diff, abs=0.01)
    assert b.cred_low == pytest.approx(f.ci_low, abs=0.01)
    # One-sided p-value and probability of being better are two sides of a coin.
    assert b.prob_treatment_better == pytest.approx(1 - f.p_value / 2, abs=0.01)
