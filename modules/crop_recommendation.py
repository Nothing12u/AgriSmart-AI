"""AI Crop Recommendation: district what-if prediction + the original NPK model."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src import storage
from src.crop_model import predict_classic, predict_topk, train_classic_model, train_crop_model
from src.preprocessing import (BASE_NUMERIC_FEATURES, SOIL_FEATURES, CLIMATE_FEATURES, RAW_MODEL_FEATURES,
                               out_of_range_warnings, validate_crop_input)
from src.ui import dataset_or_prompt, disclaimer, get_crop_metrics, get_crop_model, get_district_df, page_title

LABELS = {"elevation_m": "Elevation (m)", "soil_ph_h2o_0_30cm": "Soil pH", "soil_total_n_g_kg_0_30cm": "Total N (g/kg)",
          "soil_soc_g_kg_0_30cm": "Organic carbon (g/kg)", "soil_cec_cmol_kg_0_30cm": "CEC (cmol/kg)", "soil_clay_pct_0_30cm": "Clay (%)",
          "soil_sand_pct_0_30cm": "Sand (%)", "soil_silt_pct_0_30cm": "Silt (%)", "soil_bulk_density_kg_dm3_0_30cm": "Bulk density (kg/dm³)",
          "soil_org_c_density_kg_m3_0_30cm": "Org. C density (kg/m³)", "soil_coarse_frag_pct_0_30cm": "Coarse fragments (%)",
          "temp_mean_c": "Mean temp (°C)", "temp_max_c": "Max temp (°C)", "temp_min_c": "Min temp (°C)", "humidity_pct": "Humidity (%)",
          "rainfall_mm": "Season rainfall (mm)", "rain_days_proxy_mm_per_day": "Rain intensity (mm/day)", "solar_mj_m2_day": "Solar (MJ/m²/day)",
          "wind_m_s": "Wind (m/s)", "annual_rainfall_mm": "Annual rainfall (mm)", "annual_temp_mean_c": "Annual mean temp (°C)",
          "annual_humidity_pct": "Annual humidity (%)"}


def _train_ui() -> None:
    st.warning("No trained crop model found.", icon="🧠")
    st.code("python scripts/train_crop_model.py", language="bash")
    df = get_district_df()
    if df is None:
        st.caption("Download the dataset first (see Dataset Explorer).")
        return
    if st.button("Quick-train now (Random Forest, ~1–2 min)", type="primary"):
        with st.spinner("Training with grouped validation…"):
            train_crop_model(df=None, models=["random_forest"], cv_splits=3, stress_test=False)
        get_crop_model.clear(); get_crop_metrics.clear()
        st.rerun()


def _predict_tab(df: pd.DataFrame) -> None:
    mm = get_crop_model()
    if mm is None:
        _train_ui()
        return
    pipe, meta = mm
    disclaimer("crop")
    c = st.columns(3)
    state = c[0].selectbox("State / UT", sorted(df["state"].unique()), key="cr_state")
    d_df = df[df["state"] == state]
    district = c[1].selectbox("District", sorted(d_df["district"].unique()), key="cr_district")
    dd = d_df[d_df["district"] == district]
    seasons = sorted(dd["season"].unique())
    season = c[2].selectbox("Season", meta["seasons"], index=meta["seasons"].index(seasons[0]) if seasons[0] in meta["seasons"] else 0, key="cr_season")
    base = dd[dd["season"] == season]
    if base.empty:
        st.info(f"No historical record for {district} in {season}; the baseline uses the district's other seasons for soil and the dataset median for climate.")
        base = dd
    years = sorted(base["crop_year"].unique())
    choice = st.selectbox("Baseline historical record (edit values below for a what-if)", ["Median of all years"] + [str(y) for y in years], key="cr_year")
    row = base.median(numeric_only=True) if choice == "Median of all years" else base[base["crop_year"] == int(choice)].iloc[0]
    st.caption("Soil values are district-level (SoilGrids); climate values are historical season averages, not a forecast.")
    vals = {"season": season}
    ranges = meta["training_ranges"]
    for title, feats, expanded in (("Soil characteristics", ["elevation_m"] + SOIL_FEATURES, True), ("Climate (historical season/annual)", CLIMATE_FEATURES, True)):
        with st.expander(title, expanded=expanded):
            cols = st.columns(3)
            for i, f in enumerate(feats):
                default = float(row[f]) if pd.notna(row.get(f)) else float(ranges[f]["median"])
                vals[f] = cols[i % 3].number_input(LABELS[f], value=round(default, 3), format="%.3f", key=f"cr_{f}_{state}_{district}_{season}_{choice}")
    if st.button("Predict crop", type="primary"):
        obj, errors, warns = validate_crop_input(vals)
        if errors:
            for e in errors:
                st.error(e, icon="🚫")
            return
        for w in warns + out_of_range_warnings(vals, df):
            st.warning(w, icon="⚠️")
        top = predict_topk(pipe, vals, 3)
        res = pd.DataFrame(top).rename(columns={"crop": "Crop", "probability": "Model score"})
        a, b = st.columns([1, 1])
        a.markdown(f"### Top prediction: **{top[0]['crop']}**")
        a.caption("Model score is the share of tree votes. It is not a calibrated probability or a guarantee.")
        a.dataframe(res.assign(**{"Model score": res["Model score"].map("{:.1%}".format)}), hide_index=True)
        fig = px.bar(res, x="Model score", y="Crop", orientation="h", color_discrete_sequence=["#2E7D32"], range_x=[0, 1])
        fig.update_yaxes(autorange="reversed")
        b.plotly_chart(fig)
        hist = dd[dd["season"] == season]["dominant_crop"].value_counts().rename_axis("Crop").reset_index(name="Years dominant")
        st.markdown(f"**Historically dominant in {district}, {season}:**")
        st.dataframe(hist if not hist.empty else pd.DataFrame({"Note": ["No record for this district/season"]}), hide_index=True)
        storage.log_event("crop", f"{district}, {state} / {season} -> {top[0]['crop']}", {"top3": top})
        st.download_button("Download result (CSV)", res.assign(District=district, State=state, Season=season).to_csv(index=False).encode(), "crop_prediction.csv", "text/csv")
    m = get_crop_metrics()
    if m:
        t = m["test_metrics"]
        st.caption(f"Model: {m['best_model']} · held-out districts: accuracy {t['accuracy']:.1%}, macro-F1 {t['macro_f1']:.2f}, top-3 {t['top3_accuracy']:.1%}. "
                   f"Covers {m['classes']['classes_kept']} crops.")


@st.cache_resource(show_spinner="Training the original NPK model…")
def _classic():
    return train_classic_model()


def _classic_tab() -> None:
    st.markdown("The **original project's model**: NPK + climate → one of 22 crops, from the `data.csv` kept in this repository. "
                "It is independent of the district model and uses different inputs.")
    try:
        model = _classic()
    except Exception as exc:
        st.error(f"Could not load original dataset: {exc}")
        return
    r = model["ranges"]
    cols = st.columns(4)
    names = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium", "temperature": "Temperature (°C)", "humidity": "Humidity (%)", "ph": "pH", "rainfall": "Rainfall (mm)"}
    vals = {f: cols[i % 4].number_input(names[f], min_value=0.0 if f != "temperature" else -10.0, max_value=float(r[f][1]) * 1.5, value=float((r[f][0] + r[f][1]) / 2), key=f"cl_{f}") for i, f in enumerate(model["features"])}
    if st.button("Predict with original model"):
        top = predict_classic(model, vals)
        st.markdown(f"### {top[0]['crop'].title()}")
        st.dataframe(pd.DataFrame(top).assign(probability=lambda d: d["probability"].map("{:.1%}".format)), hide_index=True)
        storage.log_event("crop_classic", f"NPK model -> {top[0]['crop']}")
    m = model["metrics"]
    st.caption(f"Stratified random 80/20 split ({m['n_train']} / {m['n_test']}): accuracy {m['accuracy']:.1%}, top-3 {m['top3_accuracy']:.1%}. "
               "This split is optimistic and the data's provenance is undocumented; treat it as a teaching baseline.")


def render() -> None:
    page_title("Crop Recommendation", "Machine-learning estimate of the historically dominant crop for a district and season.")
    t1, t2 = st.tabs(["District model (primary)", "Original NPK model"])
    with t1:
        df = dataset_or_prompt()
        if df is not None:
            _predict_tab(df)
    with t2:
        _classic_tab()
