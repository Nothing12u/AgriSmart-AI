# API and Configuration

All settings are environment variables (or Streamlit secrets with the same names). Nothing is hard-coded; `.env` is git-ignored.

| Variable | Purpose | Default |
|---|---|---|
| `WEATHER_FORECAST_URL`, `WEATHER_GEOCODING_URL` | Open-Meteo endpoints | public Open-Meteo URLs |
| `WEATHER_API_KEY` | Only for Open-Meteo commercial plans (sent as `apikey`) | unset |
| `DATA_GOV_API_KEY`, `DATA_GOV_RESOURCE_ID` | data.gov.in market API | unset |
| `DATA_GOV_API_URL` | data.gov.in base | `https://api.data.gov.in/resource` |
| `LLM_PROVIDER` | `none`, `anthropic`, `openai`, `openai_compatible` | `none` |
| `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` | LLM access (model name is required; none is assumed) | unset |
| `EMBEDDING_BACKEND` | `tfidf` (offline) or `sbert` (needs `sentence-transformers`) | `tfidf` |
| `AGRISMART_LITE_MODE`, `AGRISMART_MAX_UPLOAD_MB`, `AGRISMART_MIN_CLASS_ROWS`, `AGRISMART_HTTP_TIMEOUT` | tunables | 0, 5, 100, 15 |

## Weather: Open-Meteo
No key is required for non-commercial use (check Open-Meteo's terms for your use). Requests use `current`, `daily` and `hourly` variables
(temperature, humidity, precipitation, wind, weather code, precipitation probability, FAO ET₀). Errors are mapped to: network, rate limit, API error,
invalid location, bad response. **Verification status:** the development sandbox could not reach Open-Meteo, so the live integration was tested
only against mocked responses shaped like the documented format. Run the app once on your machine to confirm it end-to-end.

## Market data
Two supported routes, both writing to the local SQLite store (`data/processed/agrismart.sqlite`):
1. **CSV import (recommended, no key):** export from Agmarknet (agmarknet.gov.in), the Open Government Data platform (data.gov.in), or another official bulk download, then import in *Market Intelligence*. Column names are auto-mapped.
2. **data.gov.in API:** register at data.gov.in for an API key, find a mandi-price resource, and set `DATA_GOV_RESOURCE_ID` to its id. When this project was written the
   catalogue page for the "current daily price" resource stated that no API existed for it, and the sandbox could not reach `api.data.gov.in`, so the API path is **implemented but unverified**. If it does not work for your resource, use route 1.

"Current daily price" feeds only give today's records; history accumulates locally from the day you start fetching. The app always shows the date of the latest record and never forecasts.

## LLM for the assistant
Without a key the assistant still runs and shows cited passages (extractive mode). To enable written answers:
```
LLM_PROVIDER=anthropic          # or openai / openai_compatible (Ollama, vLLM, etc. via LLM_BASE_URL)
LLM_API_KEY=...
LLM_MODEL=<model name from your provider>
```
The prompt restricts answers to the retrieved passages, requires `[n]` citations and a fixed refusal sentence when the passages are insufficient.
