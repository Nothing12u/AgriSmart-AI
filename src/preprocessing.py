"""Cleaning, leakage control, class filtering and the sklearn preprocessing pipeline."""
from __future__ import annotations

import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, model_validator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data_loader import GROUP, TARGET
from src.feature_engineering import ENGINEERED_FEATURES

# --- Predictors (all verified to exist in the real CSV). Static soil uses the 0-30 cm layer; the
# 0-5 cm columns are near-duplicates (documented in the dataset's data dictionary).
SOIL_FEATURES = [
    "soil_ph_h2o_0_30cm", "soil_total_n_g_kg_0_30cm", "soil_soc_g_kg_0_30cm", "soil_cec_cmol_kg_0_30cm",
    "soil_clay_pct_0_30cm", "soil_sand_pct_0_30cm", "soil_silt_pct_0_30cm",
    "soil_bulk_density_kg_dm3_0_30cm", "soil_org_c_density_kg_m3_0_30cm", "soil_coarse_frag_pct_0_30cm",
]
CLIMATE_FEATURES = [
    "temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct", "rainfall_mm",
    "rain_days_proxy_mm_per_day", "solar_mj_m2_day", "wind_m_s",
    "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct",
]
BASE_NUMERIC_FEATURES = ["elevation_m"] + SOIL_FEATURES + CLIMATE_FEATURES
CATEGORICAL_FEATURES = ["season"]
RAW_MODEL_FEATURES = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES  # what callers must supply
NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_FEATURES

# --- Never used as predictors
LEAKAGE_COLUMNS = ["dominant_crop", "dominant_share", "dominant_yield", "top3_crops",
                   "crops_share_ge_10pct", "n_crops", "total_area_ha"]
IDENTIFIER_COLUMNS = ["district_key", "Dist_LGD", "state", "district", "crop_year",
                      "centroid_lat", "centroid_lon"]
NEAR_DUPLICATE_PREFIX = "_0_5cm"


def assert_no_leakage(feature_columns) -> None:
    bad = [c for c in feature_columns if c in LEAKAGE_COLUMNS or c in IDENTIFIER_COLUMNS or c.endswith(NEAR_DUPLICATE_PREFIX)]
    if bad:
        raise ValueError(f"Forbidden predictor columns present: {bad}")


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Whitespace-normalise text columns and drop rows without a target. No values are invented."""
    df = df.copy()
    for c in ("state", "district", "season", TARGET):
        df[c] = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    df[TARGET] = df[TARGET].str.replace(r"\s*&\s*", " & ", regex=True)  # 'Rapeseed &Mustard' -> 'Rapeseed & Mustard'
    return df.dropna(subset=[TARGET]).reset_index(drop=True)


def filter_rare_classes(df: pd.DataFrame, min_rows: int) -> tuple[pd.DataFrame, dict]:
    """Keep crops with at least ``min_rows`` examples; report exactly what was dropped.

    Classes with a handful of rows (e.g. 1-3) cannot be learned or evaluated by grouped
    cross-validation, so they are excluded from the model (but kept in the Dataset Explorer).
    """
    counts = df[TARGET].value_counts()
    kept = counts[counts >= min_rows].index
    dropped = counts[counts < min_rows]
    out = df[df[TARGET].isin(kept)].reset_index(drop=True)
    info = {"min_rows": min_rows, "classes_kept": len(kept), "classes_dropped": int(dropped.size),
            "rows_dropped": int(dropped.sum()), "rows_dropped_pct": float(100 * dropped.sum() / len(df)),
            "dropped_classes": {str(k): int(v) for k, v in dropped.items()}}
    return out, info


def build_xy(df: pd.DataFrame):
    X = df[RAW_MODEL_FEATURES].copy()
    assert_no_leakage(X.columns)
    return X, df[TARGET].astype(str).reset_index(drop=True), df[GROUP].astype(str).reset_index(drop=True)


def build_preprocessor(scale: bool = False) -> ColumnTransformer:
    """Impute numerics (median), one-hot encode season. Trees need no scaling."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        from sklearn.preprocessing import StandardScaler
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [("num", Pipeline(steps), NUMERIC_FEATURES),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)],
        remainder="drop", verbose_feature_names_out=False)


# ---------------------------------------------------------------- input validation
SEASONS = ("Kharif", "Rabi", "Whole Year", "Summer", "Autumn", "Winter")


class CropInput(BaseModel):
    """Validated what-if input for the crop model. Hard physical bounds; plausibility is a warning."""
    season: Literal["Kharif", "Rabi", "Whole Year", "Summer", "Autumn", "Winter"]
    elevation_m: float = Field(ge=-500, le=9000)
    soil_ph_h2o_0_30cm: float = Field(ge=3, le=10)
    soil_total_n_g_kg_0_30cm: float = Field(ge=0, le=30)
    soil_soc_g_kg_0_30cm: float = Field(ge=0, le=600)
    soil_cec_cmol_kg_0_30cm: float = Field(ge=0, le=150)
    soil_clay_pct_0_30cm: float = Field(ge=0, le=100)
    soil_sand_pct_0_30cm: float = Field(ge=0, le=100)
    soil_silt_pct_0_30cm: float = Field(ge=0, le=100)
    soil_bulk_density_kg_dm3_0_30cm: float = Field(ge=0.2, le=2.5)
    soil_org_c_density_kg_m3_0_30cm: float = Field(ge=0, le=200)
    soil_coarse_frag_pct_0_30cm: float = Field(ge=0, le=100)
    temp_mean_c: float = Field(ge=-60, le=60)
    temp_max_c: float = Field(ge=-60, le=70)
    temp_min_c: float = Field(ge=-70, le=60)
    humidity_pct: float = Field(ge=0, le=100)
    rainfall_mm: float = Field(ge=0, le=10000)
    rain_days_proxy_mm_per_day: float = Field(ge=0, le=300)
    solar_mj_m2_day: float = Field(ge=0, le=40)
    wind_m_s: float = Field(ge=0, le=60)
    annual_rainfall_mm: float = Field(ge=0, le=15000)
    annual_temp_mean_c: float = Field(ge=-60, le=60)
    annual_humidity_pct: float = Field(ge=0, le=100)

    @model_validator(mode="after")
    def _consistency(self):
        if not (self.temp_min_c <= self.temp_mean_c <= self.temp_max_c):
            raise ValueError("Temperatures must satisfy min <= mean <= max")
        if self.annual_rainfall_mm + 1e-6 < self.rainfall_mm:
            raise ValueError("Season rainfall cannot exceed annual rainfall")
        return self


def validate_crop_input(values: dict) -> tuple[CropInput | None, list[str], list[str]]:
    """Return (validated_input, errors, warnings). Never raises on bad user input."""
    try:
        obj = CropInput(**{k: values[k] for k in RAW_MODEL_FEATURES if k in values})
    except ValidationError as exc:
        errs = [f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()]
        return None, errs, []
    except (TypeError, KeyError) as exc:
        return None, [str(exc)], []
    warnings = []
    s = obj.soil_sand_pct_0_30cm + obj.soil_silt_pct_0_30cm + obj.soil_clay_pct_0_30cm
    if abs(s - 100) > 5:
        warnings.append(f"Sand + silt + clay = {s:.1f}% (expected about 100%).")
    return obj, [], warnings


def out_of_range_warnings(values: dict, reference: pd.DataFrame) -> list[str]:
    """Warn when an input lies outside the training range (the model would be extrapolating)."""
    msgs = []
    for c in BASE_NUMERIC_FEATURES:
        if c in values and c in reference:
            lo, hi = float(reference[c].min()), float(reference[c].max())
            if not (lo <= float(values[c]) <= hi):
                msgs.append(f"{c} = {values[c]:.2f} is outside the training range [{lo:.2f}, {hi:.2f}].")
    return msgs
