"""AgriSmart AI - Intelligent Agricultural Decision Support System (Streamlit entry point).

Run:  streamlit run app.py
"""
from __future__ import annotations

import traceback

import streamlit as st

from config import settings
from src.ui import hero, inject_css
from src.utils import get_logger

st.set_page_config(page_title="AgriSmart AI", page_icon="🌾", layout="wide", initial_sidebar_state="expanded")
log = get_logger("app")

from modules import (dashboard, dataset_explorer, disease_detection, crop_recommendation, fertilizer_advisor,  # noqa: E402
                     market_intelligence, methodology, model_evaluation, rag_assistant, soil_intelligence,
                     weather_intelligence)

PAGES = {
    "🏠 Home Dashboard": dashboard.render,
    "🗂️ Dataset Explorer": dataset_explorer.render,
    "🌱 Soil Intelligence": soil_intelligence.render,
    "🌾 Crop Recommendation": crop_recommendation.render,
    "🧪 Fertilizer Advisor": fertilizer_advisor.render,
    "⛅ Weather Intelligence": weather_intelligence.render,
    "🍃 Plant Disease Detection": disease_detection.render,
    "💬 AI Agricultural Assistant": rag_assistant.render,
    "📈 Market Intelligence": market_intelligence.render,
    "📊 Model Evaluation": model_evaluation.render,
    "ℹ️ About and Methodology": methodology.render,
}


def main() -> None:
    inject_css()
    with st.sidebar:
        st.markdown("## 🌾 AgriSmart AI")
        st.caption(settings.APP_SUBTITLE)
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="nav")
        st.divider()
        st.caption("Predictions are decision-support estimates. Verify with local agricultural experts.")
        if settings.LITE_MODE:
            st.caption("Lite mode is ON (heavy modules disabled).")
    if page.startswith("🏠"):
        hero(settings.APP_NAME, settings.APP_SUBTITLE)
    try:
        PAGES[page]()
    except Exception as exc:  # never crash the whole app because one module failed
        log.error("Module %s failed: %s\n%s", page, exc, traceback.format_exc())
        st.error(f"This module hit an unexpected problem: {type(exc).__name__}: {exc}", icon="🚫")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


main()
