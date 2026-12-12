"""Dataset download, validation and loading for the district-level crop dataset."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import settings
from src.utils import get_logger, human_bytes, sha256_file

log = get_logger("data_loader")

TARGET = "dominant_crop"
GROUP = "district_key"

# Columns that must exist in the real file (verified against the actual CSV, not the docs).
REQUIRED_COLUMNS = [
    "district_key", "state", "district", "crop_year", "season", "centroid_lat", "centroid_lon",
    "elevation_m", "soil_ph_h2o_0_30cm", "soil_total_n_g_kg_0_30cm", "soil_soc_g_kg_0_30cm",
    "soil_cec_cmol_kg_0_30cm", "soil_clay_pct_0_30cm", "soil_sand_pct_0_30cm",
    "soil_silt_pct_0_30cm", "soil_bulk_density_kg_dm3_0_30cm", "soil_org_c_density_kg_m3_0_30cm",
    "soil_coarse_frag_pct_0_30cm", "temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct",
    "rainfall_mm", "rain_days_proxy_mm_per_day", "solar_mj_m2_day", "wind_m_s",
    "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct", TARGET,
]

# Physically plausible ranges used for validation (violations are reported, not silently fixed).
PLAUSIBLE_RANGES = {
    "soil_ph_h2o_0_30cm": (3, 10), "humidity_pct": (0, 100), "annual_humidity_pct": (0, 100),
    "soil_clay_pct_0_30cm": (0, 100), "soil_sand_pct_0_30cm": (0, 100), "soil_silt_pct_0_30cm": (0, 100),
    "temp_mean_c": (-60, 60), "rainfall_mm": (0, 10000), "crop_year": (1990, 2025),
}


class DatasetMissingError(FileNotFoundError):
    """Raised when the dataset file is not present; the message tells the user how to get it."""


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def download_file(url: str, dest: Path, *, force: bool = False, timeout: float = 120,
                  min_bytes: int = 1024) -> Path:
    """Stream-download ``url`` to ``dest`` atomically. Returns the destination path."""
    dest = Path(dest)
    if dest.exists() and not force:
        log.info("Already present: %s (%s)", dest, human_bytes(dest.stat().st_size))
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            if Path(tmp).stat().st_size < min_bytes:
                raise ValueError(f"Downloaded file is suspiciously small ({Path(tmp).stat().st_size} B)")
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    log.info("Saved %s (%s)", dest, human_bytes(dest.stat().st_size))
    return dest


def download_district_dataset(force: bool = False) -> Path:
    settings.ensure_dirs()
    path = download_file(settings.DISTRICT_DATASET_URL, settings.DISTRICT_DATASET_PATH, force=force,
                         min_bytes=1_000_000)
    for url, name in ((settings.DISTRICT_DICTIONARY_URL, "DATA_DICTIONARY.csv"),
                      (settings.DISTRICT_DATACARD_URL, "DATA_CARD.md")):
        try:
            download_file(url, settings.RAW_DIR / name, force=force)
        except Exception as exc:  # documentation files are optional
            log.warning("Could not fetch %s: %s", name, exc)
    return path


def validate_district_dataset(df: pd.DataFrame) -> ValidationReport:
    """Check the schema and basic sanity of the district dataset against what the code needs."""
    rep = ValidationReport(ok=True)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        rep.ok = False
        rep.errors.append(f"Missing required columns: {missing}")
        return rep
    if df.empty:
        rep.ok = False
        rep.errors.append("Dataset is empty")
        return rep
    if df[TARGET].isna().any():
        rep.ok = False
        rep.errors.append(f"{int(df[TARGET].isna().sum())} rows have a missing target ({TARGET})")
    numeric = [c for c in REQUIRED_COLUMNS if c not in ("district_key", "state", "district", "season", TARGET)]
    for c in numeric:
        if not pd.api.types.is_numeric_dtype(df[c]):
            rep.ok = False
            rep.errors.append(f"Column {c} is not numeric ({df[c].dtype})")
    for c, (lo, hi) in PLAUSIBLE_RANGES.items():
        if c in df and pd.api.types.is_numeric_dtype(df[c]):
            bad = int(((df[c] < lo) | (df[c] > hi)).sum())
            if bad:
                rep.warnings.append(f"{bad} values of {c} fall outside [{lo}, {hi}]")
    dup_full = int(df.duplicated().sum())
    dup_key = int(df.duplicated(["district_key", "crop_year", "season"]).sum())
    if dup_full or dup_key:
        rep.warnings.append(f"Duplicates: {dup_full} full-row, {dup_key} by (district, year, season)")
    feat_nulls = int(df[numeric].isna().sum().sum())
    if feat_nulls:
        rep.warnings.append(f"{feat_nulls} missing numeric feature values (imputed inside the pipeline)")
    rep.stats = {"rows": len(df), "columns": df.shape[1], "districts": int(df["district_key"].nunique()),
                 "states": int(df["state"].nunique()), "seasons": int(df["season"].nunique()),
                 "classes": int(df[TARGET].nunique()),
                 "years": [int(df["crop_year"].min()), int(df["crop_year"].max())],
                 "duplicates_full": dup_full, "duplicates_key": dup_key}
    return rep


def load_district_dataset(path: Path | str | None = None, validate: bool = True) -> pd.DataFrame:
    path = Path(path or settings.DISTRICT_DATASET_PATH)
    if not path.exists():
        raise DatasetMissingError(
            f"District dataset not found at {path}.\n"
            "Run:  python scripts/download_datasets.py   (or use the 'Download dataset' button in the app)."
        )
    df = pd.read_csv(path, low_memory=False)
    if validate:
        rep = validate_district_dataset(df)
        if not rep.ok:
            raise ValueError("Dataset validation failed: " + "; ".join(rep.errors))
        for w in rep.warnings:
            log.warning(w)
    return df


def data_quality_report(df: pd.DataFrame) -> dict:
    """Missing values, duplicates, dtypes and class imbalance, as plain data."""
    counts = df[TARGET].value_counts()
    return {
        "shape": list(df.shape),
        "missing": df.isna().sum()[lambda s: s > 0].to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "dtypes": df.dtypes.astype(str).value_counts().to_dict(),
        "n_classes": int(counts.size),
        "majority_class": str(counts.index[0]),
        "majority_share": float(counts.iloc[0] / counts.sum()),
        "imbalance_ratio_max_min": float(counts.iloc[0] / counts.iloc[-1]),
        "classes_below_30_rows": int((counts < 30).sum()),
        "classes_below_100_rows": int((counts < 100).sum()),
    }


def load_classic_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """The original repository dataset (N, P, K, temperature, humidity, ph, rainfall, label)."""
    path = Path(path or settings.CLASSIC_DATASET_PATH)
    if not path.exists():
        raise DatasetMissingError(f"Original dataset not found at {path}")
    df = pd.read_csv(path)
    expected = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]
    if list(df.columns) != expected:
        raise ValueError(f"Unexpected columns in {path}: {list(df.columns)}")
    return df
