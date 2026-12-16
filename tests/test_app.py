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
    assert "be more than the 5,000 who saw it" in _html(at)
    assert "Fix the highlighted box above" in _html(at)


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
    assert "Not interpretable" in page


def test_home_page_offers_three_paths():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    page = _html(at)
    for title in ("Plan a test", "Analyze my results", "See an example"):
        assert title in page
    at.button(key="go_Plan").click().run()
    assert "14,751" in _html(at)


def test_plan_table_follows_split():
    # 20% on the new version: the answer and the table must use the same uneven split.
    at = _app("Plan", plan_share=20)
    assert not at.exception
    page = _html(at)
    assert "people on the old version" in page
    table = at.dataframe[0].value
    yours = table[table["Smallest change"].str.contains("yours")].iloc[0]
    assert yours["Old version"] != yours["New version"]
    assert yours["Old version"] in page and yours["New version"] in page


def test_plan_bad_inputs_replace_the_answer():
    for state in ({"plan_base": 0.0}, {"plan_base": 100.0}, {"plan_daily": 0}, {"plan_rel": 0.0}):
        at = _app("Plan", **state)
        assert not at.exception
        page = _html(at)
        assert "highlighted box" in page, state
        assert "You need about" not in page, state


def test_totals_zero_people_is_an_error_not_a_stale_answer():
    at = _app("Analyze", analyze_source="totals", t_n_old=0, t_k_old=0)
    assert not at.exception
    assert "at least 30 people needed" in _html(at)
    assert "Ship the new version" not in _html(at)


def test_totals_hides_options_that_cannot_apply():
    at = _app("Analyze", analyze_source="totals")
    labels = [w.label for w in at.multiselect]
    assert "Must not get worse" not in labels
    assert not any("CUPED" in label for label in labels)


def test_plan_for_an_average_with_cuped():
    at = _app("Plan", plan_metric="average", plan_mean=50.0, plan_sd=80.0, plan_rel=5.0)
    assert not at.exception
    plain = _html(at)
    at2 = _app("Plan", plan_metric="average", plan_mean=50.0, plan_sd=80.0, plan_rel=5.0, plan_rho=0.7)
    assert "CUPED cuts the people needed by 49%" in _html(at2)
    assert plain != _html(at2)


def test_plan_unit_switch_keeps_the_same_change():
    at = _app("Plan")
    at.selectbox(key="plan_kind").set_value("percentage points").run()
    assert at.number_input(key="plan_pp").value == 1.0  # +10% relative on a 10% rate = +1 pp
    assert "14,751" in _html(at)


def test_plan_long_test_gets_a_warning():
    at = _app("Plan", plan_base=2.0)  # 2% baseline, +10%, 5,000/day: about 33 days
    assert not at.exception
    assert any("over four weeks" in i.value for i in at.info)


def test_pricing_example_compares_three_versions():
    at = _app("Examples", example="pricing")
    assert not at.exception
    page = _html(at)
    assert "Ship “Annual plan first”" in page
    assert "On its own this would look like a win" in page  # social proof, p ≈ 0.027 > 0.025
    assert "The three checks: Annual plan first vs Current page" in page

