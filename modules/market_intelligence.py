"""Market Intelligence: real Agmarknet-style price records (imported or fetched), never fabricated."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src import market_service as ms
from src.ui import disclaimer, page_title


def render() -> None:
    page_title("Market Intelligence", "Historical mandi price records from official sources. Not live quotes and not forecasts.")
    disclaimer("market")
    df = ms.load_prices()
    with st.expander("Add data (import CSV or fetch from data.gov.in)", expanded=df.empty):
        st.markdown("Export a CSV from **Agmarknet** (agmarknet.gov.in) or the **Open Government Data** platform (data.gov.in) and import it. "
                    "Columns are auto-mapped (date, state, district, market, commodity, variety, min/max/modal price).")
        up = st.file_uploader("Price CSV", type=["csv"])
        if up and st.button("Import CSV"):
            try:
                r = ms.import_csv(up, source=f"csv:{up.name}")
                st.success(f"{r['new_rows']} new records imported ({r['valid_rows']} valid of {r['rows_in_file']} rows).")
                st.rerun()
            except ms.MarketError as e:
                st.error(str(e), icon="🚫")
        st.markdown("**API (optional):** set `DATA_GOV_API_KEY` and `DATA_GOV_RESOURCE_ID` in `.env` (see docs/API_CONFIGURATION.md).")
        c = st.columns(3)
        fs, fc = c[0].text_input("State filter"), c[1].text_input("Commodity filter")
        if c[2].button("Fetch latest from API"):
            try:
                with st.spinner("Fetching…"):
                    r = ms.fetch_from_api({"state": fs, "commodity": fc})
                st.success(f"Fetched {r['fetched']} records ({r['new_rows']} new).")
                st.rerun()
            except ms.MarketError as e:
                st.error(str(e), icon={"config": "⚙️", "network": "📡"}.get(e.kind, "🚫"))
    if df.empty:
        st.info("No price records stored yet. Import a CSV or configure the API above. Nothing is shown until real data is available.", icon="📭")
        return
    latest = df["date"].max()
    age = (pd.Timestamp.today().normalize() - latest).days
    st.markdown(f"**Latest record in store: {latest:%d %b %Y}** ({age} days ago) · {len(df):,} records · "
                f"{df['commodity'].nunique()} commodities · {df['market'].nunique()} markets. Price unit: {ms.PRICE_UNIT}.")
    if age > 7:
        st.warning("The latest record is more than a week old: these are historical prices, not current market prices.", icon="⏳")
    c = st.columns(4)
    com = c[0].selectbox("Commodity", sorted(df["commodity"].dropna().unique()))
    d1 = df[df["commodity"] == com]
    state = c[1].selectbox("State", ["All"] + sorted(d1["state"].replace("", pd.NA).dropna().unique()))
    d1 = d1 if state == "All" else d1[d1["state"] == state]
    dist = c[2].selectbox("District", ["All"] + sorted(d1["district"].replace("", pd.NA).dropna().unique()))
    d1 = d1 if dist == "All" else d1[d1["district"] == dist]
    mk_all = sorted(d1["market"].replace("", pd.NA).dropna().unique())
    mks = c[3].multiselect("Markets", mk_all, default=mk_all[:3])
    f = ms.filter_prices(d1, markets=mks or None)
    if f.empty:
        st.info("No records for this selection.")
        return
    tr = ms.price_trend(f)
    m = st.columns(3)
    m[0].metric("Median modal price (last 30 days of data)", f"₹{tr['latest_median_modal']:,.0f}/qtl")
    if "change_pct" in tr:
        m[1].metric("Change vs previous 30 days", f"{tr['change_pct']:+.1f}%")
    else:
        m[1].metric("Change vs previous 30 days", "n/a", help="Not enough earlier records")
    m[2].metric("Records in window", tr["n_records_window"])
    s = ms.daily_series(f)
    st.plotly_chart(px.line(s, x="date", y="modal_price", color="market", markers=True, title="Historical modal price by market (₹/quintal)"))
    cmp_ = ms.market_comparison(f)
    st.subheader("Market comparison (last 30 days of available data)")
    st.dataframe(cmp_, hide_index=True)
    st.plotly_chart(px.bar(cmp_.head(15), x="median_modal", y="market", orientation="h", color_discrete_sequence=["#2E7D32"], title="Median modal price by market"))
    st.subheader("Latest available records")
    st.dataframe(f.sort_values("date", ascending=False).head(100), hide_index=True)
    st.download_button("Download report (CSV)", ms.build_report_csv(f), "market_report.csv", "text/csv")
    st.caption("No price forecast is offered: it would need a validated forecasting model and enough history.")
