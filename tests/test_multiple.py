"""Multiple-comparison corrections and A/B/n analysis."""

import numpy as np
import pandas as pd
import pytest

from abkit import Decision, analyze, analyze_multi, bonferroni, holm
from abkit.datasets import simulate_pricing


def test_holm_matches_known_values():
    # Same as R's p.adjust(c(.01, .04, .03, .005), "holm").
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert bonferroni([0.01, 0.3]) == pytest.approx([0.02, 0.6])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # monotone, capped at 1
    assert holm([0.01, 0.9]) == pytest.approx([0.02, 0.9])
    assert holm([]) == []


def test_holm_controls_familywise_error():
    # Five null metrics: uncorrected, a false "win" somewhere is common (~23%);
    # Holm keeps it near 5%.
    rng = np.random.default_rng(1)
    any_raw = any_holm = 0
    for _ in range(2000):
        p = rng.random(5)
        any_raw += (p < 0.05).any()
        any_holm += (np.array(holm(list(p))) < 0.05).any()
    assert any_raw / 2000 > 0.18
    assert any_holm / 2000 == pytest.approx(0.05, abs=0.015)


def _shop(n=4000, seed=0, lifts=(0.0, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    rows = {"group": np.repeat(["a", "b"], n)}
    for i, lift in enumerate(lifts):
        rows[f"m{i}"] = rng.normal(10, 3, 2 * n) * np.where(rows["group"] == "b", 1 + lift, 1)
    return pd.DataFrame(rows)


def test_secondary_metrics_are_corrected_but_primary_and_guardrails_are_not():
    df = _shop()
    res = analyze(df, "group", "a", "b", {"m0": "continuous", "m1": "continuous", "m2": "continuous"},
                  primary="m0", bootstrap=False, bayesian=False)
    assert res.metrics["m0"].p_adjusted is None
    assert res.corrected == ("m1", "m2")
    for m in ("m1", "m2"):
        assert res.metrics[m].p_adjusted >= res.metrics[m].p_value
    res_g = analyze(df, "group", "a", "b", {"m0": "continuous", "m1": "continuous", "m2": "continuous"},
                    primary="m0", guardrails=["m1"], bootstrap=False, bayesian=False)
    assert res_g.metrics["m1"].p_adjusted is None  # guardrails stay sensitive
    assert res_g.corrected == ()  # a family of one needs no correction


def test_pricing_example_shows_why_correction_matters():
    df = simulate_pricing()
    metrics = {"subscribed": "binary", "kept_30d": "binary"}
    multi = analyze_multi(df, "version", "current", ["annual_first", "social_proof"], metrics,
                          primary="subscribed", guardrails=["kept_30d"], bootstrap=False)
    assert multi.srm.status == "ok"
    assert multi.decision == Decision.SHIP
    assert multi.winner == "annual_first"
    social = multi.arms["social_proof"]
    # On its own social_proof would look like a win (p < 0.05) ...
    assert social.metrics["subscribed"].p_value < 0.05
    # ... but with two versions each is tested at 0.025, so it isn't.
    assert social.alpha == pytest.approx(0.025)
    assert not social.metrics["subscribed"].is_significant
    assert multi.to_frame()["version"].nunique() == 2


def test_multi_srm_covers_all_groups():
    df = simulate_pricing(n_per_group=3000)
    df = pd.concat([df, df[df.version == "social_proof"].head(600)])  # inflate one arm
    multi = analyze_multi(df, "version", "current", ["annual_first", "social_proof"],
                          {"subscribed": "binary"}, primary="subscribed", bootstrap=False, bayesian=False)
    assert multi.srm.is_mismatch
    assert multi.decision == Decision.INVESTIGATE
    assert all(r.decision == Decision.INVESTIGATE for r in multi.arms.values())


def test_multi_rejects_bad_groups():
    df = simulate_pricing(n_per_group=500)
    with pytest.raises(ValueError):
        analyze_multi(df, "version", "current", [], {"subscribed": "binary"})
    with pytest.raises(ValueError):
        analyze_multi(df, "version", "current", ["current"], {"subscribed": "binary"})
    with pytest.raises(ValueError):
        analyze_multi(df, "version", "current", ["nope"], {"subscribed": "binary"})
