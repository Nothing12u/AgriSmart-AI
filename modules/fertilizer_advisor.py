"""Fertilizer Advisor: transparent rules engine over soil-test values (no application rates)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import fertilizer_engine as fe
from src import storage
from src.data_loader import DatasetMissingError, load_classic_dataset
from src.ui import chip, disclaimer, page_title


def render() -> None:
    page_title("Fertilizer Advisor", "Independent of the crop model. Uses your soil-test values and a documented rules table.")
    disclaimer("fertilizer")
    rules = fe.load_rules()
    lim = rules["rating_profile"]
    try:
        classic = load_classic_dataset()
        crops = sorted(set(classic["label"]) | set(["Wheat", "Rice", "Maize", "Cotton", "Potato", "Groundnut", "Soyabean", "Sugarcane"]))
    except DatasetMissingError:
        classic, crops = None, ["Wheat", "Rice", "Maize", "Cotton", "Potato", "Groundnut", "Soyabean", "Sugarcane"]
    with st.form("fert"):
        c = st.columns(3)
        crop = c[0].selectbox("Crop", crops)
        soil_type = c[1].selectbox("Soil type", list(rules["soil_type_notes"]), index=1)
        ph = c[2].number_input("Soil pH", 3.0, 11.0, 6.8, 0.1)
        c = st.columns(3)
        n = c[0].number_input("Available N (kg/ha)", 0.0, 2000.0, 250.0, 5.0)
        p = c[1].number_input("Available P (kg/ha)", 0.0, 500.0, 15.0, 1.0)
        k = c[2].number_input("Available K (kg/ha)", 0.0, 2000.0, 200.0, 5.0)
        go_ = st.form_submit_button("Analyse", type="primary")
    st.caption(f"Rating limits: {lim['name']} (source cited in config/fertilizer_rules.json). {lim['note']}")
    if go_:
        try:
            r = fe.recommend(crop, ph, n, p, k, soil_type)
        except ValueError as exc:
            st.error(str(exc), icon="🚫")
            return
        cols = st.columns(4)
        for col, nu in zip(cols, fe.NUTRIENTS):
            col.markdown(f"**{nu}**<br>{chip(r['status'][nu])}", unsafe_allow_html=True)
        cols[3].markdown(f"**pH**<br>{chip({'acidic': 'low', 'normal': 'high', 'alkaline': 'medium'}[r['ph_status']], r['ph_status'].title())}", unsafe_allow_html=True)
        fig = go.Figure()
        for nu, v, key in (("N", n, "available_n_kg_ha"), ("P", p, "available_p_kg_ha"), ("K", k, "available_k_kg_ha")):
            L = lim[key]
            fig.add_trace(go.Bar(x=[nu], y=[v], name=f"{nu} measured", marker_color="#2E7D32"))
            fig.add_shape(type="line", x0=[*"NPK"].index(nu) - .4, x1=[*"NPK"].index(nu) + .4, y0=L["low_below"], y1=L["low_below"], line=dict(color="#C62828", dash="dash"))
            fig.add_shape(type="line", x0=[*"NPK"].index(nu) - .4, x1=[*"NPK"].index(nu) + .4, y0=L["high_above"], y1=L["high_above"], line=dict(color="#1565C0", dash="dash"))
        fig.update_layout(title="Measured vs rating limits (red dashed = low limit, blue dashed = high limit)", showlegend=False, yaxis_title="kg/ha", yaxis_type="log")
        st.plotly_chart(fig)
        st.subheader("Nutrient status")
        for e in r["explanations"]:
            st.markdown(f"- {e}")
        for cau in r["cautions"]:
            st.warning(cau, icon="⚠️")
        st.subheader("Fertilizer options")
        if r["fertilizer_options"]:
            st.dataframe(pd.DataFrame(r["fertilizer_options"]).rename(columns=str.title), hide_index=True)
        st.subheader("Application guidance")
        for g in r["guidance"]:
            st.markdown(f"- {g}")
        st.caption(r["disclaimer"])
        storage.log_event("fertilizer", f"{crop}: N {r['status']['N']}, P {r['status']['P']}, K {r['status']['K']}")
        st.download_button("Download advisory (JSON)", pd.Series(r).to_json(indent=2).encode(), "fertilizer_advisory.json", "application/json")
        if classic is not None:
            with st.expander("Context: typical values in the original course dataset (not an agronomic standard)"):
                ref = fe.reference_ranges_from_classic(classic)
                row = ref[ref["crop"].str.lower() == crop.lower()]
                st.dataframe(row if not row.empty else ref, hide_index=True)
                st.caption("Provenance, units and test methods of this dataset are undocumented. Not used in the recommendation logic.")
    st.subheader("Fertilizer comparison")
    st.dataframe(fe.comparison_table(), hide_index=True)
