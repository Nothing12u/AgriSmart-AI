"""Derived features and soil-interpretation helpers (no target information used)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add stateless, target-free features. Used as the first step of the model pipeline."""
    X = X.copy()
    X["temp_range_c"] = X["temp_max_c"] - X["temp_min_c"]
    annual = X["annual_rainfall_mm"].astype(float).replace(0, np.nan)
    X["season_rain_share"] = (X["rainfall_mm"].astype(float) / annual).clip(0, 1)
    return X


ENGINEERED_FEATURES = ["temp_range_c", "season_rain_share"]


def usda_texture_class(sand: float, silt: float, clay: float) -> str | None:
    """USDA soil texture class from sand/silt/clay percentages (rescaled to sum to 100)."""
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in (sand, silt, clay)):
        return None
    total = sand + silt + clay
    if total <= 0:
        return None
    sand, silt, clay = (100.0 * v / total for v in (sand, silt, clay))
    if silt + 1.5 * clay < 15:
        return "Sand"
    if silt + 1.5 * clay >= 15 and silt + 2 * clay < 30:
        return "Loamy sand"
    if (7 <= clay < 20 and sand > 52 and silt + 2 * clay >= 30) or (clay < 7 and silt < 50 and silt + 2 * clay >= 30):
        return "Sandy loam"
    if 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52:
        return "Loam"
    if (silt >= 50 and 12 <= clay < 27) or (50 <= silt < 80 and clay < 12):
        return "Silt loam"
    if silt >= 80 and clay < 12:
        return "Silt"
    if 20 <= clay < 35 and silt < 28 and sand > 45:
        return "Sandy clay loam"
    if 27 <= clay < 40 and 20 < sand <= 45:
        return "Clay loam"
    if 27 <= clay < 40 and sand <= 20:
        return "Silty clay loam"
    if clay >= 35 and sand > 45:
        return "Sandy clay"
    if clay >= 40 and silt >= 40:
        return "Silty clay"
    if clay >= 40 and sand <= 45 and silt < 40:
        return "Clay"
    return "Loam"  # boundary fall-through (should be rare)


# USDA-NRCS soil reaction classes (pH in water).
_PH_BANDS = [(4.5, "Extremely acid"), (5.1, "Very strongly acid"), (5.6, "Strongly acid"),
             (6.1, "Moderately acid"), (6.6, "Slightly acid"), (7.4, "Neutral"),
             (7.9, "Slightly alkaline"), (8.5, "Moderately alkaline"), (9.1, "Strongly alkaline")]


def ph_class(ph: float | None) -> str | None:
    if ph is None or (isinstance(ph, float) and np.isnan(ph)):
        return None
    for upper, label in _PH_BANDS:
        if ph < upper:
            return label
    return "Very strongly alkaline"
