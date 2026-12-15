"""Smoke test: the web app renders the offline demo without errors."""

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_app_runs_simulated_demo():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=60)
    at.run()  # first preset needs a download; only check the offline one below
    radio = at.sidebar.radio[0]
    at = radio.set_value(radio.options[2]).run()
    assert not at.exception
    assert any("Ship the new version" in str(h.proto) for h in at.get("html"))


def test_app_runs_from_totals():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=60)
    at.run()
    radio = at.sidebar.radio[0]
    at = radio.set_value("totals").run()
    assert not at.exception
    # 450/5000 vs 520/5000 is a significant lift (p ≈ 0.02).
    assert any("Ship the new version" in str(h.proto) for h in at.get("html"))

