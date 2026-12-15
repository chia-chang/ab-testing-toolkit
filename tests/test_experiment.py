import numpy as np
import pandas as pd
import pytest

from abkit import Decision, analyze


def make_df(n_c, n_t, p_c, p_t, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "group": ["A"] * n_c + ["B"] * n_t,
        "converted": np.r_[rng.binomial(1, p_c, n_c), rng.binomial(1, p_t, n_t)],
        "revenue": np.r_[rng.exponential(5, n_c), rng.exponential(5, n_t)],
    })


METRICS = {"converted": "binary", "revenue": "continuous"}


def test_ship_when_primary_improves():
    df = make_df(20_000, 20_000, 0.10, 0.12)
    res = analyze(df, "group", "A", "B", METRICS, primary="converted", bootstrap=False)
    assert res.decision == Decision.SHIP


def test_dont_ship_when_primary_worsens():
    df = make_df(20_000, 20_000, 0.12, 0.10)
    res = analyze(df, "group", "A", "B", METRICS, primary="converted", bootstrap=False)
    assert res.decision == Decision.DONT_SHIP


def test_no_clear_winner_without_effect():
    df = make_df(20_000, 20_000, 0.10, 0.10, seed=5)
    res = analyze(df, "group", "A", "B", METRICS, primary="converted", bootstrap=False)
    assert res.decision == Decision.NO_CLEAR_WINNER


def test_srm_overrides_everything():
    df = make_df(20_000, 18_000, 0.10, 0.12)
    res = analyze(df, "group", "A", "B", METRICS, primary="converted", bootstrap=False)
    assert res.srm.is_mismatch
    assert res.decision == Decision.INVESTIGATE
    assert "Investigate" in res.to_markdown()


def test_harmed_guardrail_blocks_ship():
    df = make_df(20_000, 20_000, 0.10, 0.12)
    rng = np.random.default_rng(1)
    df["retained"] = np.r_[rng.binomial(1, 0.5, 20_000), rng.binomial(1, 0.45, 20_000)]
    res = analyze(
        df, "group", "A", "B", {**METRICS, "retained": "binary"},
        primary="converted", guardrails=["retained"], bootstrap=False,
    )
    assert res.metrics["converted"].diff > 0
    assert res.decision == Decision.DONT_SHIP


def test_report_and_frame_render():
    df = make_df(5_000, 5_000, 0.10, 0.11)
    res = analyze(df, "group", "A", "B", METRICS, primary="converted")
    md = res.to_markdown()
    assert "SRM check" in md and "Robustness check" in md
    assert len(res.to_frame()) == 3


def test_input_errors():
    df = make_df(100, 100, 0.1, 0.1)
    with pytest.raises(KeyError):
        analyze(df, "group", "A", "B", {"missing": "binary"})
    with pytest.raises(ValueError):
        analyze(df, "group", "A", "C", METRICS)
    with pytest.raises(ValueError):
        analyze(df, "group", "A", "B", {"revenue": "weird"})


def test_trivial_but_significant_win_is_not_shipped():
    df = make_df(200_000, 200_000, 0.100, 0.103, seed=2)
    res = analyze(df, "group", "A", "B", {"converted": "binary"}, primary="converted",
                  bootstrap=False, min_relative_lift=0.05)
    assert res.metrics["converted"].is_significant
    assert res.too_small_to_matter
    assert res.decision == Decision.NO_CLEAR_WINNER
    assert "Not worth shipping" in res.to_markdown()


def test_ci_label_follows_alpha():
    df = make_df(5_000, 5_000, 0.10, 0.11)
    md = analyze(df, "group", "A", "B", METRICS, primary="converted", alpha=0.10).to_markdown()
    assert "90% CI" in md and "95% CI" not in md
