"""Smoke tests: every mode of the web app renders without errors (offline data only)."""

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = "../app/streamlit_app.py"


def _app(mode: str, **state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["mode"] = mode
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def _html(at: AppTest) -> str:
    return " ".join(str(h.proto) for h in at.get("html"))


def test_simulated_example():
    at = _app("Examples", example="shop")
    assert not at.exception
    page = _html(at)
    assert "Ship the new version" in page
    assert "Simulated data" in page
    assert "CUPED" in page


def test_totals_mode():
    at = _app("Analyze", analyze_source="totals")
    assert not at.exception
    # 450/5000 vs 520/5000 is a significant lift (p ≈ 0.02).
    assert "Ship the new version" in _html(at)


def test_totals_errors_are_specific():
    at = _app("Analyze", analyze_source="totals", t_k_old=6000)
    assert not at.exception
    assert any("can't be bigger" in e.value for e in at.error)


def test_totals_survive_mode_switch():
    at = _app("Analyze", analyze_source="totals", t_n_old=4321)
    at.session_state["mode"] = "Plan"
    at.run()
    at.session_state["mode"] = "Analyze"
    at.run()
    assert at.session_state["t_n_old"] == 4321


def test_minimum_worthwhile_lift():
    # The 450 -> 520 lift is +15.6%: real, but below a 20% bar.
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["mode"] = "Analyze"
    at.session_state["analyze_source"] = "totals"
    at.run()
    at.number_input(key="min_lift").set_value(20.0).run()
    assert not at.exception
    assert "Not worth shipping" in _html(at)


def test_upload_example_loader():
    at = _app("Analyze", analyze_source="upload", sample="daily")
    assert not at.exception
    assert "Showing the example file" in at.info[0].value
    assert "The answer" in _html(at)


def test_plan_mode_matches_acceptance_numbers():
    at = _app("Plan")
    assert not at.exception
    page = _html(at)
    # 10% baseline, +10% relative, alpha 0.05, power 80%, 5,000/day, 50/50.
    assert "14,751" in page
    assert "7" in page  # 6 days of traffic, rounded up to one full week


def test_plan_deadline_mode():
    at = _app("Plan", plan_goal="I have a deadline")
    assert not at.exception
    assert "smallest detectable change" in _html(at)


def test_broken_split_marks_steps_as_reference_only():
    # The shop data is split 50/50; claiming a planned 40% share trips the SRM alarm.
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["mode"] = "Examples"
    at.session_state["example"] = "shop"
    at.run()
    at.number_input(key="planned_share").set_value(40).run()
    assert not at.exception
    page = _html(at)
    assert "For reference only" in page
    assert "Very sure" not in page


def test_home_page_offers_three_paths():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    page = _html(at)
    for title in ("Plan a test", "Analyze my results", "See an example"):
        assert title in page
    at.button(key="go_Plan").click().run()
    assert "14,751" in _html(at)
