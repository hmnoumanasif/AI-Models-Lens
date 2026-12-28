"""Smoke tests for the ML-only Streamlit interface."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_starts_without_fetching_or_training():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert any(title.value == "Intelligence Index" for title in app.title)
    assert any(button.label == "Fetch Language data" for button in app.sidebar.button)
    assert any(button.label == "Train Model" for button in app.button)
    assert any("Fetch Language data first" in item.value for item in app.info)
    assert "results" not in app.session_state


def test_only_ml_categories_are_visible():
    app = AppTest.from_file(APP, default_timeout=60).run()
    labels = [button.label for button in app.button]
    assert all(category in labels for category in ["Language", "Image", "Video", "Speech"])
    assert not any(label in {"Overview", "Providers", "Pricing", "Pipeline", "Data quality"} for label in labels)


def test_switching_category_does_not_trigger_training():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.button(key="tab_Image").click().run()
    assert not app.exception
    assert app.session_state["category"] == "Image"
    assert app.session_state["task_key"] == "image_t2i"
    assert not app.session_state.get("trained_status")
