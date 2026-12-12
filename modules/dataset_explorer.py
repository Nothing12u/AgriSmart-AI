"""Dataset Explorer: filters, quality report, distributions, correlations, downloads."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import data_quality_report
from src.preprocessing import BASE_NUMERIC_FEATURES, LEAKAGE_COLUMNS
from src.ui import dataset_or_prompt, disclaimer, page_title


def render() -> None:
    page_title("Dataset Explorer", "India District Crop Dataset, 1997–2015 (verified against the real file).")
    df = dataset_or_prompt()
    if df is None:
        return
    q = data_quality_report(df)
    t1, t2, t3, t4 = st.tabs(["Browse & filter", "Distributions", "Quality report", "Correlations"])
    with t1:
        c = st.columns(4)
        states = c[0].multiselect("State", sorted(df["state"].dropna().unique()))
        seasons = c[1].multiselect("Season", sorted(df["season"].dropna().unique()))
        crops = c[2].multiselect("Dominant crop", sorted(df["dominant_crop"].dropna().unique()))
        y0, y1 = int(df["crop_year"].min()), int(df["crop_year"].max())
        yrs = c[3].slider("Crop year", y0, y1, (y0, y1))
        f = df[df["crop_year"].between(*yrs)]
        for col, sel in (("state", states), ("season", seasons), ("dominant_crop", crops)):
            if sel:
                f = f[f[col].isin(sel)]
        st.caption(f"{len(f):,} of {len(df):,} records match.")
        if f.empty:
            st.info("No records match these filters. Widen the selection.")
        else:
            st.dataframe(f.head(1000), hide_index=True)
            st.download_button("Download filtered CSV", f.to_csv(index=False).encode(), "agrismart_filtered.csv", "text/csv")
    with t2:
        counts = df["dominant_crop"].value_counts().rename_axis("crop").reset_index(name="rows")
        top = st.slider("Show top N crops", 5, len(counts), 20)
        st.plotly_chart(px.bar(counts.head(top), x="rows", y="crop", orientation="h", color_discrete_sequence=["#2E7D32"],
                               title="Class balance: rows per dominant crop").update_yaxes(autorange="reversed"))
        st.plotly_chart(px.bar(df.groupby("state").size().rename("rows").reset_index().sort_values("rows"), x="rows", y="state",
                               orientation="h", color_discrete_sequence=["#8D6E63"], title="Rows per state"))
        feat = st.selectbox("Feature distribution", BASE_NUMERIC_FEATURES, index=BASE_NUMERIC_FEATURES.index("rainfall_mm"))
        st.plotly_chart(px.histogram(df, x=feat, color="season", nbins=50, barmode="overlay", opacity=0.6))
    with t3:
        a, b, c = st.columns(3)
        a.metric("Rows × columns", f"{q['shape'][0]:,} × {q['shape'][1]}")
        b.metric("Duplicate rows", q["duplicates"])
        c.metric("Majority class", f"{q['majority_class']} ({q['majority_share']:.0%})")
        st.markdown(f"**Class imbalance:** {q['n_classes']} classes; {q['classes_below_100_rows']} have fewer than 100 rows and "
                    f"{q['classes_below_30_rows']} fewer than 30. The crop model keeps classes with ≥ 100 rows and reports exactly what was dropped.")
        st.markdown("**Missing values (only these columns have any):**")
        st.dataframe(pd.Series(q["missing"], name="missing").rename_axis("column").reset_index(), hide_index=True)
        st.markdown(f"**Columns excluded from predictors to avoid target leakage:** `{', '.join(LEAKAGE_COLUMNS)}`. "
                    "Location identifiers, year and the near-duplicate 0–5 cm soil columns are also excluded.")
        disclaimer("crop")
    with t4:
        corr = df[BASE_NUMERIC_FEATURES].corr()
        st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto", height=700,
                                  title="Pearson correlation of model features"))
