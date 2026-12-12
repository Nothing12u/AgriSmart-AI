"""Home dashboard: overview, dataset statistics, module status, model info, recent activity."""
from __future__ import annotations

import importlib.util

import pandas as pd
import streamlit as st

from config import settings
from src import market_service, rag_engine, storage
from src.disease_model import disease_model_available
from src.ui import card, cards, get_crop_metrics, get_district_df


def _module_status() -> pd.DataFrame:
    df = get_district_df()
    rows = [
        ("Dataset Explorer / Soil Intelligence", "Ready" if df is not None else "Needs dataset", "python scripts/download_datasets.py"),
        ("Crop Recommendation", "Ready" if settings.CROP_PIPELINE_PATH.exists() else "Needs training", "python scripts/train_crop_model.py"),
        ("Fertilizer Advisor", "Ready", "Rules engine, works offline"),
        ("Weather Intelligence", "Ready (needs internet)", f"Provider: {settings.WEATHER_FORECAST_URL}"),
        ("Plant Disease Detection",
         "Ready" if disease_model_available() and importlib.util.find_spec("tensorflow") else
         ("Needs model" if importlib.util.find_spec("tensorflow") else "Needs TensorFlow (optional)"),
         "pip install -r requirements-dl.txt; python scripts/train_disease_model.py"),
        ("AI Agricultural Assistant", ("Ready" if rag_engine.index_exists() else "Needs index") +
         (" + LLM" if rag_engine.llm_status()["configured"] else " (extractive mode)"), "Build index on the assistant page"),
        ("Market Intelligence", f"{len(market_service.load_prices()):,} records stored", "Import an Agmarknet CSV or configure data.gov.in"),
    ]
    return pd.DataFrame(rows, columns=["Module", "Status", "Setup / note"])


def render() -> None:
    st.markdown(
        "**AgriSmart AI** extends the original crop-recommendation project into an integrated decision-support "
        "system: district-level crop prediction, soil and fertilizer intelligence, live weather, plant-disease "
        "detection, a source-grounded agricultural assistant and market records, in one application.")
    df = get_district_df()
    st.subheader("Dataset statistics")
    if df is None:
        st.warning("District dataset not downloaded yet. Open **Dataset Explorer** or run `python scripts/download_datasets.py`.", icon="📦")
    else:
        cards([("Records", f"{len(df):,}", "district × year × season"), ("Districts", df["district_key"].nunique(), f"{df['state'].nunique()} states / UTs"),
               ("Seasons", df["season"].nunique(), "Kharif, Rabi, …"), ("Crop classes", df["dominant_crop"].nunique(), "observed dominant crops"),
               ("Years", f"{df['crop_year'].min()}–{df['crop_year'].max()}", "historical, not live")])
    st.subheader("Modules")
    st.dataframe(_module_status(), hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model information")
        m = get_crop_metrics()
        if m:
            t = m["test_metrics"]
            st.markdown(f"**Crop model:** `{m['best_model']}` — held-out districts: accuracy **{t['accuracy']:.1%}**, "
                        f"macro-F1 **{t['macro_f1']:.2f}**, top-3 accuracy **{t['top3_accuracy']:.1%}** "
                        f"({m['classes']['classes_kept']} crops, trained {m['created_utc'][:10]}).")
            st.caption("Metrics come from the training run stored in docs/results; see Model Evaluation.")
        else:
            st.info("No crop model trained yet. Train it from **Crop Recommendation** or via `scripts/train_crop_model.py`.")
    with c2:
        st.subheader("Data sources")
        st.markdown(
            "- **Crops, soil, climate:** India District Crop Dataset 1997–2015 (data.gov.in DES labels, ISRIC SoilGrids 2.0, NASA POWER), CC BY 4.0\n"
            "- **Original project data:** Crop recommendation CSV in this repository (N, P, K, climate)\n"
            "- **Weather:** Open-Meteo (live)\n- **Disease images:** PlantVillage (CC BY-SA 3.0)\n- **Market:** Agmarknet / data.gov.in records you import or fetch")

    st.subheader("Recent activity")
    ev = storage.recent_events(8)
    if ev:
        st.dataframe(pd.DataFrame(ev), hide_index=True)
    else:
        st.caption("No predictions yet. Results from Crop Recommendation, Fertilizer Advisor and Disease Detection appear here.")
