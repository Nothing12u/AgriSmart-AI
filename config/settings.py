"""Central configuration.

Secrets and tunables are read from environment variables (optionally loaded from a
local ``.env`` file) or from Streamlit secrets. Nothing secret is stored in code.
See ``.env.example`` and ``docs/API_CONFIGURATION.md``.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
except Exception:  # pragma: no cover - dotenv missing is fine
    pass

ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "AgriSmart AI"
APP_SUBTITLE = "Intelligent Agricultural Decision Support System"
SEED = 42


def get_setting(name: str, default: str | None = None) -> str | None:
    """Return a setting from the environment, then Streamlit secrets, then default."""
    value = os.environ.get(name)
    if value not in (None, ""):
        return value
    try:  # Streamlit secrets are only available inside a Streamlit runtime
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


def _dir(env_name: str, default: Path) -> Path:
    return Path(os.environ.get(env_name) or default)


DATA_DIR = _dir("AGRISMART_DATA_DIR", ROOT / "data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
MODELS_DIR = _dir("AGRISMART_MODELS_DIR", ROOT / "models")
CROP_MODEL_DIR = MODELS_DIR / "crop"
DISEASE_MODEL_DIR = MODELS_DIR / "disease"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
RESULTS_DIR = ROOT / "docs" / "results"  # small JSON/CSV evaluation reports (versioned)
STARTER_KB_DIR = ROOT / "knowledge_base"  # project-authored starter notes (versioned)
USER_DOCS_DIR = EXTERNAL_DIR / "documents"  # user-supplied PDFs / text for the RAG assistant
RAG_INDEX_DIR = ARTIFACTS_DIR / "rag_index"
DB_PATH = PROCESSED_DIR / "agrismart.sqlite"
FERTILIZER_RULES_PATH = ROOT / "config" / "fertilizer_rules.json"
DISEASE_INFO_PATH = ROOT / "config" / "disease_info.json"

# ---- Primary dataset (verified against the real file; see docs/DATASET_AND_METHOD.md)
DISTRICT_DATASET_NAME = "india_district_crop_dataset_1997_2015.csv"
DISTRICT_DATASET_URL = (
    "https://raw.githubusercontent.com/priyanshupriyank04/india-district-crop-dataset/"
    "main/data/final/india_district_crop_dataset_1997_2015.csv"
)
DISTRICT_DICTIONARY_URL = (
    "https://raw.githubusercontent.com/priyanshupriyank04/india-district-crop-dataset/"
    "main/data/DATA_DICTIONARY.csv"
)
DISTRICT_DATACARD_URL = (
    "https://raw.githubusercontent.com/priyanshupriyank04/india-district-crop-dataset/"
    "main/docs/DATA_CARD.md"
)
DISTRICT_DATASET_PATH = RAW_DIR / DISTRICT_DATASET_NAME
CLASSIC_DATASET_PATH = ROOT / "data.csv"  # the original repository dataset (preserved)

# ---- Crop model
CROP_PIPELINE_PATH = CROP_MODEL_DIR / "crop_pipeline.joblib"
CROP_METADATA_PATH = CROP_MODEL_DIR / "crop_metadata.json"
CROP_METRICS_PATH = RESULTS_DIR / "crop_model_metrics.json"
MIN_CLASS_ROWS = int(get_setting("AGRISMART_MIN_CLASS_ROWS", "100") or 100)

# ---- Upload limits (disease detection)
MAX_UPLOAD_MB = float(get_setting("AGRISMART_MAX_UPLOAD_MB", "5") or 5)
ALLOWED_IMAGE_TYPES = ("jpg", "jpeg", "png")
LITE_MODE = (get_setting("AGRISMART_LITE_MODE", "0") or "0").lower() in ("1", "true", "yes")

# ---- Weather (Open-Meteo by default; no key needed for non-commercial use)
WEATHER_FORECAST_URL = get_setting("WEATHER_FORECAST_URL", "https://api.open-meteo.com/v1/forecast")
WEATHER_GEOCODING_URL = get_setting(
    "WEATHER_GEOCODING_URL", "https://geocoding-api.open-meteo.com/v1/search"
)
WEATHER_API_KEY = lambda: get_setting("WEATHER_API_KEY")  # noqa: E731 - optional, commercial plans
HTTP_TIMEOUT_S = float(get_setting("AGRISMART_HTTP_TIMEOUT", "15") or 15)

# ---- Market data (data.gov.in / Agmarknet). Key is required for the API path.
DATA_GOV_API_URL = get_setting("DATA_GOV_API_URL", "https://api.data.gov.in/resource")
DATA_GOV_RESOURCE_ID = lambda: get_setting("DATA_GOV_RESOURCE_ID")  # noqa: E731
DATA_GOV_API_KEY = lambda: get_setting("DATA_GOV_API_KEY")  # noqa: E731
MARKET_IMPORT_DIR = EXTERNAL_DIR / "market"

# ---- RAG / LLM (all optional)
LLM_PROVIDER = lambda: (get_setting("LLM_PROVIDER", "none") or "none").lower()  # noqa: E731
LLM_API_KEY = lambda: get_setting("LLM_API_KEY")  # noqa: E731
LLM_MODEL = lambda: get_setting("LLM_MODEL")  # noqa: E731
LLM_BASE_URL = lambda: get_setting("LLM_BASE_URL")  # noqa: E731
EMBEDDING_BACKEND = lambda: (get_setting("EMBEDDING_BACKEND", "tfidf") or "tfidf").lower()  # noqa: E731
EMBEDDING_MODEL = lambda: get_setting("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # noqa: E731


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, CROP_MODEL_DIR, DISEASE_MODEL_DIR,
              ARTIFACTS_DIR, RESULTS_DIR, USER_DOCS_DIR, MARKET_IMPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
