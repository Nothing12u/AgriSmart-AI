"""Weather error handling. HTTP is MOCKED here (the CI sandbox cannot reach Open-Meteo); this tests our parsing and error paths,
not the live provider. See docs/MODEL_EVALUATION.md / final report for live-API status."""
import pandas as pd
import pytest
import requests

from src import weather_service as ws


class R:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code, self._d, self.headers = status, data, headers or {}

    def json(self):
        if self._d is None:
            raise ValueError("no json")
        return self._d


FORECAST = {"latitude": 16.3, "longitude": 80.4, "elevation": 20, "timezone": "Asia/Kolkata",
            "current_units": {}, "daily_units": {},
            "current": {"time": "2026-12-12T10:00", "temperature_2m": 29.1, "relative_humidity_2m": 88, "precipitation": 0.0, "wind_speed_10m": 22, "weather_code": 3},
            "daily": {"time": ["2026-12-12", "2026-12-13"], "weather_code": [3, 80], "temperature_2m_max": [41, 33], "temperature_2m_min": [22, 1],
                      "precipitation_sum": [0, 70], "precipitation_probability_max": [10, 90], "wind_speed_10m_max": [25, 10],
                      "et0_fao_evapotranspiration": [5, None]},
            "hourly": {"time": ["2026-12-12T00:00"], "temperature_2m": [24], "relative_humidity_2m": [90], "precipitation": [0]}}


def patch(monkeypatch, *responses):
    it = iter(responses)

    def fake(url, params=None, timeout=None):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(ws.requests, "get", fake)


def test_success_parse_and_interpretation(monkeypatch):
    patch(monkeypatch, R(200, FORECAST))
    w = ws.fetch_weather(16.3, 80.4, 2, sleep=lambda s: None)
    assert w["current"]["condition"] == "Overcast" and len(w["daily"]) == 2 and pd.isna(w["daily"]["et0_fao_evapotranspiration"].iloc[1])
    msgs = " ".join(i["message"] for i in ws.agri_interpretation(w))
    assert "Very high temperatures" in msgs and "Heavy rainfall" in msgs and "frost" in msgs.lower() and "Strong winds" in msgs


def test_network_error_retries_then_raises(monkeypatch):
    patch(monkeypatch, *[requests.ConnectionError()] * 3)
    with pytest.raises(ws.WeatherError) as e:
        ws.fetch_weather(10, 10, sleep=lambda s: None)
    assert e.value.kind == "network"


def test_rate_limit_then_recovers(monkeypatch):
    patch(monkeypatch, R(429, {}, {"Retry-After": "1"}), R(200, FORECAST))
    assert ws.fetch_weather(10, 10, sleep=lambda s: None)["current"]["temperature_c"] == 29.1


def test_rate_limit_exhausted(monkeypatch):
    patch(monkeypatch, *[R(429, {})] * 3)
    with pytest.raises(ws.WeatherError) as e:
        ws.fetch_weather(10, 10, sleep=lambda s: None)
    assert e.value.kind == "rate_limit"


def test_api_error_and_bad_json(monkeypatch):
    patch(monkeypatch, R(400, {"error": True, "reason": "Latitude must be in range"}))
    with pytest.raises(ws.WeatherError, match="Latitude") as e:
        ws.fetch_weather(10, 10)
    assert e.value.kind == "api"
    patch(monkeypatch, R(200, None))
    with pytest.raises(ws.WeatherError) as e:
        ws.fetch_weather(10, 10)
    assert e.value.kind == "bad_response"


def test_missing_fields(monkeypatch):
    patch(monkeypatch, R(200, {"current": {}}))
    with pytest.raises(ws.WeatherError) as e:
        ws.fetch_weather(10, 10)
    assert e.value.kind == "bad_response"


def test_invalid_location(monkeypatch):
    with pytest.raises(ws.WeatherError) as e:
        ws.fetch_weather(123, 10)
    assert e.value.kind == "invalid_location"
    with pytest.raises(ws.WeatherError):
        ws.geocode("a")
    patch(monkeypatch, R(200, {"generationtime_ms": 0.1}))
    with pytest.raises(ws.WeatherError, match="No location") as e:
        ws.geocode("Nowhereville")
    assert e.value.kind == "invalid_location"


def test_geocode_success(monkeypatch):
    patch(monkeypatch, R(200, {"results": [{"name": "Guntur", "latitude": 16.3, "longitude": 80.4, "admin1": "Andhra Pradesh", "country": "India"}]}))
    assert ws.geocode("Guntur")[0]["name"] == "Guntur"
