"""Weather Intelligence: live Open-Meteo data, charts and rule-based agricultural interpretation."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import weather_service as ws
from src.ui import disclaimer, get_district_df, page_title

ICON = {"warning": "🚨", "caution": "⚠️", "info": "ℹ️"}


@st.cache_data(ttl=600, show_spinner="Fetching live weather…")
def _fetch(lat: float, lon: float, days: int):
    return ws.fetch_weather(lat, lon, days)


def render() -> None:
    page_title("Weather Intelligence", "Live data from Open-Meteo. Not the historical climate used to train the crop model.")
    disclaimer("weather")
    mode = st.radio("Location", ["Search by place name", "District from dataset", "Latitude / longitude"], horizontal=True)
    lat = lon = None
    name = ""
    if mode == "Search by place name":
        q = st.text_input("Village / town / district", placeholder="e.g. Guntur")
        if q:
            try:
                hits = ws.geocode(q)
                pick = st.selectbox("Matches", range(len(hits)), format_func=lambda i: f"{hits[i]['name']}, {hits[i]['admin1'] or ''}, {hits[i]['country'] or ''}")
                lat, lon, name = hits[pick]["latitude"], hits[pick]["longitude"], hits[pick]["name"]
            except ws.WeatherError as e:
                st.error(str(e), icon="🚫")
    elif mode == "District from dataset":
        df = get_district_df()
        if df is None:
            st.info("Download the district dataset first (Dataset Explorer).")
        else:
            d = df.drop_duplicates("district_key")
            s = st.selectbox("State / UT", sorted(d["state"].unique()))
            dd = d[d["state"] == s].sort_values("district")
            n = st.selectbox("District", dd["district"])
            r = dd[dd["district"] == n].iloc[0]
            lat, lon, name = float(r["centroid_lat"]), float(r["centroid_lon"]), n
            st.caption(f"Using the district centroid ({lat:.3f}, {lon:.3f}).")
    else:
        c = st.columns(2)
        lat = c[0].number_input("Latitude", -90.0, 90.0, 16.3, 0.01)
        lon = c[1].number_input("Longitude", -180.0, 180.0, 80.4, 0.01)
        name = f"{lat:.2f}, {lon:.2f}"
    days = st.slider("Forecast days", 1, 16, 7)
    if lat is None or not st.button("Get weather", type="primary"):
        st.caption("Choose a location and press **Get weather**.")
        return
    try:
        w = _fetch(lat, lon, days)
    except ws.WeatherError as e:
        icon = {"network": "📡", "rate_limit": "⏳"}.get(e.kind, "🚫")
        st.error(str(e), icon=icon)
        st.caption("No data is shown rather than fabricated values. Try again shortly.")
        return
    cur = w["current"]
    st.subheader(f"Now in {name}: {cur['condition']}")
    c = st.columns(4)
    fmt = lambda v, u: "n/a" if v != v else f"{v:.1f} {u}"  # noqa: E731 (NaN-safe)
    c[0].metric("Temperature", fmt(cur["temperature_c"], "°C"))
    c[1].metric("Humidity", fmt(cur["humidity_pct"], "%"))
    c[2].metric("Precipitation (now)", fmt(cur["precipitation_mm"], "mm"))
    c[3].metric("Wind", fmt(cur["wind_kmh"], "km/h"))
    st.caption(f"Observation time {cur['time']} ({w['timezone']}); fetched {w['fetched_at_utc']} UTC.")
    d = w["daily"]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=d["date"], y=d["precipitation_sum"], name="Rain (mm)", marker_color="#1E88E5", opacity=.6), secondary_y=True)
    fig.add_trace(go.Scatter(x=d["date"], y=d["temperature_2m_max"], name="Max °C", line=dict(color="#C62828")))
    fig.add_trace(go.Scatter(x=d["date"], y=d["temperature_2m_min"], name="Min °C", line=dict(color="#2E7D32")))
    fig.update_layout(title="Daily temperature and rainfall forecast")
    st.plotly_chart(fig)
    f2 = go.Figure([go.Bar(x=d["date"], y=d["precipitation_sum"], name="Rain (mm)", marker_color="#1E88E5"),
                    go.Scatter(x=d["date"], y=d["et0_fao_evapotranspiration"], name="Reference ET₀ (mm)", line=dict(color="#F9A825"))])
    f2.update_layout(title="Rainfall vs reference evapotranspiration")
    st.plotly_chart(f2)
    h = w["hourly"].head(72)
    f3 = make_subplots(specs=[[{"secondary_y": True}]])
    f3.add_trace(go.Scatter(x=h["datetime"], y=h["relative_humidity_2m"], name="Humidity %"), secondary_y=False)
    f3.add_trace(go.Scatter(x=h["datetime"], y=h["temperature_2m"], name="Temp °C", line=dict(color="#C62828")), secondary_y=True)
    f3.update_layout(title="Next 72 hours")
    st.plotly_chart(f3)
    st.subheader("Agricultural interpretation")
    for item in ws.agri_interpretation(w):
        st.markdown(f"{ICON[item['level']]} {item['message']}")
    st.caption("Generic rule-based heuristics, not crop-specific advice.")
    st.dataframe(d, hide_index=True)
    st.download_button("Download forecast (CSV)", d.to_csv(index=False).encode(), "forecast.csv", "text/csv")
