"""Streamlit application tests: every navigation page must render without an uncaught exception."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from config import settings

APP = Path(__file__).resolve().parents[1] / "app.py"
PAGES = ["🏠 Home Dashboard", "🗂️ Dataset Explorer", "🌱 Soil Intelligence", "🌾 Crop Recommendation", "🧪 Fertilizer Advisor",
         "⛅ Weather Intelligence", "🍃 Plant Disease Detection", "💬 AI Agricultural Assistant", "📈 Market Intelligence",
         "📊 Model Evaluation", "ℹ️ About and Methodology"]


def run(page):
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    at.sidebar.radio[0].set_value(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error or all("unexpected problem" not in e.value for e in at.error)


@pytest.mark.skipif(not settings.CROP_PIPELINE_PATH.exists() or not settings.DISTRICT_DATASET_PATH.exists(), reason="needs data + model")
def test_crop_prediction_end_to_end():
    at = run("🌾 Crop Recommendation")
    btn = [b for b in at.button if b.label == "Predict crop"]
    assert btn, "predict button missing"
    btn[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Top prediction" in m.value for m in at.markdown)


def test_fertilizer_form_submits():
    at = run("🧪 Fertilizer Advisor")
    at.number_input[1].set_value(5.0)  # low P (index: pH, N, P, K)
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Fertilizer options" in s.value for s in at.subheader)


def test_missing_llm_key_does_not_crash(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic"); monkeypatch.delenv("LLM_API_KEY", raising=False)
    at = run("💬 AI Agricultural Assistant")
    assert not at.exception
