"""Shared Streamlit UI helpers: theme, cards, cached loaders, consistent messages."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config import settings
from src.data_loader import DatasetMissingError, download_district_dataset, load_district_dataset
from src.preprocessing import clean_dataset
from src.utils import DISCLAIMERS

GREEN, DARK, LIGHT, AMBER = "#2E7D32", "#1B5E20", "#F1F6EE", "#B26A00"
PALETTE = ["#2E7D32", "#8D6E63", "#1E88E5", "#F9A825", "#6A1B9A", "#00838F", "#C62828", "#546E7A"]

_CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
h1, h2, h3 {{ color: {DARK}; }}
.as-card {{ background:{LIGHT}; border:1px solid #D5E3CF; border-radius:10px; padding:0.9rem 1.1rem; height:100%; }}
.as-card .l {{ font-size:0.78rem; text-transform:uppercase; letter-spacing:.04em; color:#566456; }}
.as-card .v {{ font-size:1.6rem; font-weight:700; color:{DARK}; line-height:1.25; }}
.as-card .s {{ font-size:0.8rem; color:#6b786b; }}
.as-hero {{ background:linear-gradient(120deg,{DARK},{GREEN}); color:white; padding:1.3rem 1.6rem; border-radius:12px; margin-bottom:1rem; }}
.as-hero h1 {{ color:white; margin:0; font-size:2rem; }} .as-hero p {{ margin:.2rem 0 0; opacity:.92; }}
.as-chip {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.8rem; font-weight:600; }}
.as-low {{ background:#FDE7E7; color:#B3261E; }} .as-medium {{ background:#FFF3D6; color:#8A5A00; }} .as-high {{ background:#E3F2E1; color:{DARK}; }}
</style>"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="as-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def page_title(title: str, caption: str | None = None) -> None:
    st.header(title)
    if caption:
        st.caption(caption)


def card(label: str, value, sub: str = "") -> str:
    return f'<div class="as-card"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def cards(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.markdown(card(*it), unsafe_allow_html=True)


def chip(level: str, text: str | None = None) -> str:
    return f'<span class="as-chip as-{level.lower()}">{text or level}</span>'


def disclaimer(kind: str) -> None:
    st.info(DISCLAIMERS[kind], icon="ℹ️")


def friendly_error(msg: str, hint: str | None = None) -> None:
    st.error(msg, icon="🚫")
    if hint:
        st.caption(hint)


# ------------------------------------------------------------------ cached loaders
@st.cache_data(show_spinner="Loading district dataset…")
def get_district_df() -> pd.DataFrame | None:
    """Cleaned district dataset or None if it has not been downloaded yet."""
    try:
        return clean_dataset(load_district_dataset())
    except DatasetMissingError:
        return None


def dataset_or_prompt() -> pd.DataFrame | None:
    """Return the dataset, or render an empty state with a download button and return None."""
    df = get_district_df()
    if df is not None:
        return df
    st.warning("The district crop dataset has not been downloaded yet (≈24 MB from GitHub).", icon="📦")
    st.code("python scripts/download_datasets.py", language="bash")
    if st.button("Download dataset now", type="primary"):
        try:
            with st.spinner("Downloading…"):
                download_district_dataset()
            get_district_df.clear()
            st.rerun()
        except Exception as exc:  # network errors etc.
            friendly_error(f"Download failed: {exc}", "Check your internet connection, or download the file manually (see docs/INSTALLATION.md).")
    return None


@st.cache_resource(show_spinner="Loading crop model…")
def get_crop_model():
    from src.crop_model import ModelMissingError, load_crop_model

    try:
        return load_crop_model()
    except ModelMissingError:
        return None


@st.cache_data
def get_crop_metrics() -> dict | None:
    from src.crop_model import load_crop_metrics

    return load_crop_metrics()


@st.cache_data
def soil_table(_df_id: int, df: pd.DataFrame) -> pd.DataFrame:
    """One row per district with static soil columns."""
    cols = ["district_key", "state", "district", "centroid_lat", "centroid_lon", "elevation_m"] + \
           [c for c in df.columns if c.startswith("soil_")]
    return df[cols].drop_duplicates("district_key").reset_index(drop=True)
