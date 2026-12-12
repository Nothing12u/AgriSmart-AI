"""Live weather via Open-Meteo (configurable). Real API responses only: no synthetic data.

Errors are raised as :class:`WeatherError` with a ``kind`` so the UI can show a precise message.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from config import settings
from src.utils import get_logger

log = get_logger("weather")

CURRENT_VARS = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code"
DAILY_VARS = ("weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
              "precipitation_probability_max,wind_speed_10m_max,et0_fao_evapotranspiration")
HOURLY_VARS = "temperature_2m,relative_humidity_2m,precipitation"

WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle", 56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain", 66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains", 80: "Slight rain showers",
    81: "Moderate rain showers", 82: "Violent rain showers", 85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


class WeatherError(Exception):
    """kind: 'network' | 'rate_limit' | 'api' | 'invalid_location' | 'bad_response'."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _get_json(url: str, params: dict, *, retries: int = 3, timeout: float | None = None,
              sleep=time.sleep) -> dict:
    timeout = timeout or settings.HTTP_TIMEOUT_S
    key = settings.WEATHER_API_KEY()
    if key:
        params = {**params, "apikey": key}
    last = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last = WeatherError("network", f"Could not reach the weather service ({type(exc).__name__}). Check your internet connection.")
            sleep(min(2 ** attempt, 4))
            continue
        if resp.status_code == 429:
            last = WeatherError("rate_limit", "The weather service rate limit was reached. Please wait a minute and try again.")
            sleep(min(float(resp.headers.get("Retry-After", 2 ** attempt)), 10))
            continue
        if resp.status_code >= 500:
            last = WeatherError("api", f"The weather service had a server error (HTTP {resp.status_code}).")
            sleep(min(2 ** attempt, 4))
            continue
        try:
            data = resp.json()
        except ValueError:
            raise WeatherError("bad_response", "The weather service returned a response that is not valid JSON.")
        if resp.status_code >= 400 or (isinstance(data, dict) and data.get("error")):
            reason = data.get("reason", f"HTTP {resp.status_code}") if isinstance(data, dict) else f"HTTP {resp.status_code}"
            raise WeatherError("api", f"Weather API rejected the request: {reason}")
        return data
    raise last or WeatherError("network", "Weather request failed")


def geocode(query: str, count: int = 5, country_code: str | None = "IN", **kw) -> list[dict]:
    query = (query or "").strip()
    if len(query) < 2:
        raise WeatherError("invalid_location", "Enter at least 2 characters of a place name.")
    params = {"name": query, "count": count, "language": "en", "format": "json"}
    if country_code:
        params["countryCode"] = country_code
    data = _get_json(settings.WEATHER_GEOCODING_URL, params, **kw)
    results = data.get("results") or []
    if not results:
        raise WeatherError("invalid_location", f"No location found for '{query}'.")
    return [{"name": r.get("name"), "admin1": r.get("admin1"), "country": r.get("country"),
             "latitude": r["latitude"], "longitude": r["longitude"], "elevation": r.get("elevation")}
            for r in results if "latitude" in r and "longitude" in r]


def _num(x):
    return np.nan if x is None else x


def fetch_weather(lat: float, lon: float, forecast_days: int = 7, **kw) -> dict:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise WeatherError("invalid_location", "Latitude/longitude out of range.")
    params = {"latitude": lat, "longitude": lon, "current": CURRENT_VARS, "daily": DAILY_VARS,
              "hourly": HOURLY_VARS, "timezone": "auto", "forecast_days": int(min(max(forecast_days, 1), 16))}
    d = _get_json(settings.WEATHER_FORECAST_URL, params, **kw)
    try:
        cur = d["current"]
        daily = pd.DataFrame(d["daily"]).rename(columns={"time": "date"})
        hourly = pd.DataFrame(d["hourly"]).rename(columns={"time": "datetime"})
    except (KeyError, ValueError) as exc:
        raise WeatherError("bad_response", f"Unexpected weather response format: missing {exc}")
    daily["date"] = pd.to_datetime(daily["date"])
    hourly["datetime"] = pd.to_datetime(hourly["datetime"])
    for df in (daily, hourly):
        for c in df.columns:
            if c not in ("date", "datetime"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
    code = cur.get("weather_code")
    return {
        "latitude": d.get("latitude"), "longitude": d.get("longitude"), "elevation": d.get("elevation"),
        "timezone": d.get("timezone"), "units": {**d.get("current_units", {}), **{f"daily_{k}": v for k, v in d.get("daily_units", {}).items()}},
        "current": {"time": cur.get("time"), "temperature_c": _num(cur.get("temperature_2m")),
                    "humidity_pct": _num(cur.get("relative_humidity_2m")), "precipitation_mm": _num(cur.get("precipitation")),
                    "wind_kmh": _num(cur.get("wind_speed_10m")), "weather_code": code,
                    "condition": WMO_CODES.get(code, "Unknown") if code is not None else "Unknown"},
        "daily": daily, "hourly": hourly, "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def agri_interpretation(weather: dict) -> list[dict]:
    """Generic, rule-based agricultural reading of a forecast. Heuristics, not crop-specific advice."""
    out: list[dict] = []
    cur, daily = weather["current"], weather["daily"]
    tmax, tmin = daily["temperature_2m_max"].max(), daily["temperature_2m_min"].min()
    rain_total = daily["precipitation_sum"].sum(min_count=1)
    et0_total = daily["et0_fao_evapotranspiration"].sum(min_count=1)
    wind_max = daily["wind_speed_10m_max"].max()
    if pd.notna(tmax) and tmax >= 40:
        out.append({"level": "warning", "message": f"Very high temperatures forecast (up to {tmax:.1f} °C): high heat-stress risk; consider irrigation timing and avoiding midday field work."})
    elif pd.notna(tmax) and tmax >= 35:
        out.append({"level": "caution", "message": f"Hot spell forecast (up to {tmax:.1f} °C): heat stress is possible for many crops, especially at flowering."})
    if pd.notna(tmin) and tmin <= 2:
        out.append({"level": "warning", "message": f"Near-freezing minimum ({tmin:.1f} °C) forecast: frost risk for sensitive crops."})
    heavy = daily[daily["precipitation_sum"] >= 64.5]
    if not heavy.empty:
        out.append({"level": "warning", "message": f"Heavy rainfall (≥ 64.5 mm/day, the IMD 'heavy rain' lower limit) forecast on {', '.join(heavy['date'].dt.strftime('%d %b'))}: risk of waterlogging and runoff; hold off fertilizer application."})
    wet = daily[daily["precipitation_sum"] >= 10]
    if not wet.empty and heavy.empty:
        out.append({"level": "info", "message": f"Rain of 10 mm or more expected on {', '.join(wet['date'].dt.strftime('%d %b'))}: plan sprays and fertilizer around it."})
    if pd.notna(wind_max) and wind_max >= 20:
        out.append({"level": "caution", "message": f"Strong winds (up to {wind_max:.0f} km/h) forecast: avoid pesticide spraying because of drift."})
    elif pd.notna(cur["wind_kmh"]) and cur["wind_kmh"] > 15:
        out.append({"level": "info", "message": f"Current wind is {cur['wind_kmh']:.0f} km/h: spraying is best done in calmer conditions."})
    if pd.notna(cur["humidity_pct"]) and pd.notna(cur["temperature_c"]) and cur["humidity_pct"] >= 85 and 15 <= cur["temperature_c"] <= 30:
        out.append({"level": "info", "message": "Warm, humid conditions favour many fungal leaf diseases: scout fields regularly."})
    if pd.notna(rain_total) and pd.notna(et0_total) and et0_total > 0:
        ratio = rain_total / et0_total
        if ratio < 0.5:
            out.append({"level": "info", "message": f"Forecast rain ({rain_total:.0f} mm) covers little of reference evapotranspiration ({et0_total:.0f} mm) over this period: irrigation may be needed, depending on crop stage and soil moisture."})
        elif ratio > 1.5:
            out.append({"level": "info", "message": f"Forecast rain ({rain_total:.0f} mm) well exceeds reference evapotranspiration ({et0_total:.0f} mm): irrigation is unlikely to be needed; check drainage."})
    if not out:
        out.append({"level": "info", "message": "No notable agricultural weather risks detected by the built-in rules for this forecast."})
    return out
