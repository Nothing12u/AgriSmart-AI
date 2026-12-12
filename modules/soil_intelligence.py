"""Soil Intelligence: district soil properties, texture, percentile indicators, crop-soil context."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.feature_engineering import ph_class, usda_texture_class
from src.ui import card, dataset_or_prompt, disclaimer, page_title

PROPS = {  # label -> (column stem, unit)
    "Soil pH (water)": ("soil_ph_h2o", "pH"), "Total nitrogen": ("soil_total_n_g_kg", "g/kg"),
    "Organic carbon": ("soil_soc_g_kg", "g/kg"), "CEC": ("soil_cec_cmol_kg", "cmol(c)/kg"),
    "Clay": ("soil_clay_pct", "%"), "Sand": ("soil_sand_pct", "%"), "Silt": ("soil_silt_pct", "%"),
    "Bulk density": ("soil_bulk_density_kg_dm3", "kg/dm³"), "Organic C density": ("soil_org_c_density_kg_m3", "kg/m³"),
    "Coarse fragments": ("soil_coarse_frag_pct", "%"),
}


def _val(row, col):
    v = row.get(col)
    return None if v is None or pd.isna(v) else float(v)


def _fmt(v, unit):
    return "Not available" if v is None else f"{v:.2f} {unit}"


def render() -> None:
    page_title("Soil Intelligence", "District-level soil from ISRIC SoilGrids 2.0 (0–30 cm, depth-weighted mean of 1 km pixels).")
    df = dataset_or_prompt()
    if df is None:
        return
    disclaimer("soil")
    soil = df.drop_duplicates("district_key")
    c1, c2 = st.columns(2)
    state = c1.selectbox("State / UT", sorted(soil["state"].dropna().unique()), key="soil_state")
    dists = soil[soil["state"] == state].sort_values("district")
    label = c2.selectbox("District", [f"{r.district} ({r.district_key})" for r in dists.itertuples()], key="soil_district")
    row = dists[dists["district_key"] == label.rsplit("(", 1)[1].rstrip(")")].iloc[0].to_dict()
    if isinstance(row.get("soil_filled_from_nearest"), str) and row["soil_filled_from_nearest"].strip():
        st.warning(f"Soil values for this district were copied from the neighbouring district '{row['soil_filled_from_nearest']}' "
                   "(urban polygon without soil pixels).", icon="⚠️")

    ph, n, soc = (_val(row, "soil_ph_h2o_0_30cm"), _val(row, "soil_total_n_g_kg_0_30cm"), _val(row, "soil_soc_g_kg_0_30cm"))
    sand, silt, clay = (_val(row, f"soil_{k}_pct_0_30cm") for k in ("sand", "silt", "clay"))
    tex = usda_texture_class(sand, silt, clay) if None not in (sand, silt, clay) else None
    cols = st.columns(4)
    cols[0].markdown(card("Soil pH", _fmt(ph, ""), ph_class(ph) or "Not available"), unsafe_allow_html=True)
    cols[1].markdown(card("Total nitrogen", _fmt(n, "g/kg"), "SoilGrids total N, not available N"), unsafe_allow_html=True)
    cols[2].markdown(card("Organic carbon", _fmt(soc, "g/kg"), ""), unsafe_allow_html=True)
    cols[3].markdown(card("Texture (USDA)", tex or "Not available", f"Sand {sand:.0f}% · Silt {silt:.0f}% · Clay {clay:.0f}%" if tex else ""), unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Soil properties", "Texture", "Quality indicators", "Crop–soil context"])
    with t1:
        rows = []
        for lab, (stem, unit) in PROPS.items():
            rows.append({"Property": lab, "Unit": unit, "0–5 cm": _val(row, f"{stem}_0_5cm"), "0–30 cm": _val(row, f"{stem}_0_30cm")})
        tab = pd.DataFrame(rows)
        st.dataframe(tab.fillna("Not available"), hide_index=True)
        pct = tab[tab["Unit"] == "%"].melt(id_vars=["Property", "Unit"], var_name="Layer", value_name="Value").dropna()
        if not pct.empty:
            st.plotly_chart(px.bar(pct, x="Property", y="Value", color="Layer", barmode="group", title="Percentage properties by depth layer (%)",
                                   color_discrete_sequence=["#8D6E63", "#2E7D32"]))
    with t2:
        if tex:
            st.markdown(f"**USDA texture class: {tex}** (from sand/silt/clay at 0–30 cm).")
        s = soil.dropna(subset=["soil_sand_pct_0_30cm", "soil_silt_pct_0_30cm", "soil_clay_pct_0_30cm"])
        fig = px.scatter_ternary(s, a="soil_clay_pct_0_30cm", b="soil_sand_pct_0_30cm", c="soil_silt_pct_0_30cm", hover_name="district",
                                 opacity=0.35, color_discrete_sequence=["#9E9E9E"])
        if tex:
            fig.add_trace(go.Scatterternary(a=[clay], b=[sand], c=[silt], mode="markers", name="Selected district",
                                            marker=dict(size=14, color="#C62828", symbol="diamond")))
        fig.update_layout(title="All districts (grey) and the selected district (red) on the texture triangle", height=520)
        st.plotly_chart(fig)
    with t3:
        st.caption("Each indicator is the selected district's percentile rank among all districts in the dataset (data-derived, not a standard).")
        items = []
        for lab in ("Soil pH (water)", "Total nitrogen", "Organic carbon", "CEC", "Bulk density", "Organic C density", "Coarse fragments"):
            col = f"{PROPS[lab][0]}_0_30cm"
            v = _val(row, col)
            if v is not None:
                items.append({"Indicator": lab, "Value": round(v, 2), "Unit": PROPS[lab][1], "Percentile among districts": round(100 * (soil[col] < v).mean(), 0)})
        ind = pd.DataFrame(items)
        st.dataframe(ind, hide_index=True)
        if not ind.empty:
            st.plotly_chart(px.bar(ind, x="Percentile among districts", y="Indicator", orientation="h", range_x=[0, 100],
                                   color_discrete_sequence=["#2E7D32"]))
        st.caption("Interpretation: a high organic-carbon percentile means richer organic matter than most districts, a high bulk-density percentile "
                   "means more compact soil than most. These are relative, not agronomic thresholds.")
    with t4:
        hist = df[df["district_key"] == row["district_key"]]
        top = hist.groupby(["season", "dominant_crop"]).size().rename("years").reset_index().sort_values("years", ascending=False)
        st.markdown("**Crops that were dominant in this district historically (count of district-years):**")
        st.dataframe(top.head(15), hide_index=True)
        crop = st.selectbox("Compare this district's soil with districts where a crop was dominant", sorted(df["dominant_crop"].unique()))
        sub = df[df["dominant_crop"] == crop].drop_duplicates("district_key")
        if len(sub) < 5:
            st.info(f"Only {len(sub)} district(s) had {crop} as dominant crop, too few for a meaningful comparison.")
        else:
            feat = st.selectbox("Soil property", [k for k in PROPS if k in ("Soil pH (water)", "Organic carbon", "Clay", "Sand", "CEC")])
            col = f"{PROPS[feat][0]}_0_30cm"
            fig = px.box(sub, y=col, points="all", title=f"{feat} in {len(sub)} districts where {crop} was dominant")
            v = _val(row, col)
            if v is not None:
                fig.add_hline(y=v, line_color="#C62828", annotation_text="selected district")
            st.plotly_chart(fig)
            st.caption("Dominant crop reflects economics and irrigation as well as soil; overlap here is context, not a suitability verdict.")
