"""Headless UI integration tests for all 5 Cynbit LeadIQ Streamlit pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_all_pages_render_without_exceptions() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate through every radio page in the sidebar
    pages = [
        "Overview Dashboard",
        "AI Inquiry Analyzer",
        "Lead Management & Review",
        "Response & Brief Studio",
        "Model Evaluation & Architecture",
    ]
    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"


def test_streamlit_analyzer_submits_healthcare_preset() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("AI Inquiry Analyzer").run()
    assert not at.exception

    # Choose the Healthcare preset and submit the inquiry form
    at.selectbox[0].set_value("Healthcare AI + WhatsApp (Assessment Example)").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) >= 4
