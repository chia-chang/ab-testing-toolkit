import numpy as np
import pytest

from abkit import two_proportion_ztest
from abkit.planning import detectable_lift, sample_size_mean, sample_size_proportion


def test_acceptance_numbers():
    # Reference values from the planning spec (two-sided, pooled-variance formula).
    plan = sample_size_proportion(0.10, 0.10)
    assert plan.n_control == plan.n_treatment == 14_751
    assert plan.n_total == 29_502
    assert plan.days_needed(5_000) == 6
    assert sample_size_proportion(0.02, 0.10).n_control == 80_682
    assert sample_size_proportion(0.10, min_absolute_lift=0.02).n_control == 3_841


def test_planned_size_delivers_the_promised_power():
    plan = sample_size_proportion(0.10, 0.10, power=0.8)
    rng = np.random.default_rng(0)
    n_sims = 400
    hits = sum(
        two_proportion_ztest(rng.binomial(1, 0.10, plan.n_control),
                             rng.binomial(1, 0.11, plan.n_treatment)).is_significant
        for _ in range(n_sims)
    )
    assert hits / n_sims == pytest.approx(0.80, abs=0.05)


def test_uneven_split_needs_more_users_in_total():
    even = sample_size_proportion(0.10, 0.10, treatment_share=0.5)
    uneven = sample_size_proportion(0.10, 0.10, treatment_share=0.1)
    assert uneven.n_total > even.n_total
    assert uneven.n_treatment < uneven.n_control


def test_cuped_shrinks_the_sample():
    plain = sample_size_mean(50, 40, 0.05)
    cuped = sample_size_mean(50, 40, 0.05, variance_reduction=0.5)
    assert cuped.n_control == pytest.approx(plain.n_control / 2, rel=0.01)


def test_detectable_lift_inverts_sample_size():
    mde = detectable_lift(0.10, 14_751)
    assert mde == pytest.approx(0.10, abs=0.002)


@pytest.mark.parametrize("kwargs", [
    dict(baseline=0, min_relative_lift=0.1),
    dict(baseline=0.5, min_relative_lift=1.5),
    dict(baseline=0.1, min_relative_lift=0.1, alpha=0),
])
def test_bad_inputs(kwargs):
    with pytest.raises(ValueError):
        sample_size_proportion(**kwargs)
