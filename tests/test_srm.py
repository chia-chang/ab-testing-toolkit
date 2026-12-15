import numpy as np
import pytest

from abkit import srm_check


def test_balanced_split_is_ok():
    r = srm_check({"a": 50_000, "b": 50_000})
    assert r.status == "ok"
    assert r.p_value == pytest.approx(1.0)


def test_cookie_cats_split_is_borderline():
    # Known values for the Cookie Cats dataset.
    r = srm_check({"gate_30": 44_700, "gate_40": 45_489})
    assert r.p_value == pytest.approx(0.0086, abs=1e-4)
    assert r.status == "warning"
    assert not r.is_mismatch


def test_clear_mismatch_is_flagged():
    r = srm_check({"a": 52_000, "b": 48_000})
    assert r.is_mismatch
    assert r.status == "mismatch"


def test_unequal_design_is_respected():
    # 90/10 design with a 90/10 outcome is healthy...
    assert srm_check([90_000, 10_000], [0.9, 0.1]).status == "ok"
    # ...but the same counts against a 50/50 design are not.
    assert srm_check([90_000, 10_000]).is_mismatch


def test_false_alarm_rate_matches_alpha():
    rng = np.random.default_rng(1)
    n_sims, alpha = 4_000, 0.01
    alarms = 0
    for _ in range(n_sims):
        a = rng.binomial(10_000, 0.5)
        alarms += srm_check([a, 10_000 - a], alpha=alpha).is_mismatch
    assert alarms / n_sims == pytest.approx(alpha, abs=0.006)


def test_input_validation():
    with pytest.raises(ValueError):
        srm_check([100])
    with pytest.raises(ValueError):
        srm_check([100, 100], [1, 1, 1])
