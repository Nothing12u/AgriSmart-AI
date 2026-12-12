import json

import numpy as np
import pandas as pd
import pytest

from config import settings
from src import preprocessing as pp
from src.crop_model import (candidate_models, load_crop_model, make_pipeline, predict_topk, topk_accuracy,
                            train_classic_model, train_crop_model, predict_classic)
from src.data_loader import load_district_dataset

needs_data = pytest.mark.skipif(not settings.DISTRICT_DATASET_PATH.exists(), reason="district dataset not downloaded")


def test_no_leakage_columns_in_features():
    pp.assert_no_leakage(pp.RAW_MODEL_FEATURES)
    for c in ("dominant_crop", "dominant_share", "dominant_yield", "top3_crops", "total_area_ha", "crop_year", "district_key", "centroid_lat"):
        assert c not in pp.RAW_MODEL_FEATURES
    with pytest.raises(ValueError):
        pp.assert_no_leakage(["temp_mean_c", "dominant_share"])


def test_input_validation():
    good = {f: 10.0 for f in pp.BASE_NUMERIC_FEATURES}
    good.update(season="Kharif", soil_ph_h2o_0_30cm=6.5, humidity_pct=60, annual_humidity_pct=60, temp_min_c=5, temp_mean_c=10, temp_max_c=15,
             rainfall_mm=100, annual_rainfall_mm=900, soil_clay_pct_0_30cm=30, soil_sand_pct_0_30cm=40, soil_silt_pct_0_30cm=30,
             soil_bulk_density_kg_dm3_0_30cm=1.3, solar_mj_m2_day=18, wind_m_s=2)
    obj, errs, warns = pp.validate_crop_input(good)
    assert obj is not None and not errs and not warns
    assert pp.validate_crop_input({**good, "humidity_pct": 140})[1]
    assert pp.validate_crop_input({**good, "season": "Monsoon"})[1]
    assert pp.validate_crop_input({**good, "temp_min_c": 20})[1]  # min > mean
    assert pp.validate_crop_input({**good, "rainfall_mm": 2000})[1]  # season > annual
    assert pp.validate_crop_input({**good, "soil_sand_pct_0_30cm": 10})[2]  # texture does not sum to 100 -> warning
    assert pp.validate_crop_input({"season": "Kharif"})[1]  # missing fields


def test_topk_accuracy():
    proba = np.array([[0.1, 0.5, 0.4], [0.7, 0.2, 0.1]])
    assert topk_accuracy(["b", "c"], proba, np.array(["a", "b", "c"]), 1) == 0.5
    assert topk_accuracy(["b", "c"], proba, np.array(["a", "b", "c"]), 3) == 1.0


@pytest.fixture(scope="module")
def small():
    if not settings.DISTRICT_DATASET_PATH.exists():
        pytest.skip("district dataset not downloaded")
    df = load_district_dataset()
    keys = df["district_key"].drop_duplicates().sample(200, random_state=0)
    return df[df["district_key"].isin(keys)]


@needs_data
def test_group_split_and_training_roundtrip(small, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CROP_PIPELINE_PATH", tmp_path / "m.joblib")
    monkeypatch.setattr(settings, "CROP_METADATA_PATH", tmp_path / "m.json")
    monkeypatch.setattr(settings, "CROP_METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    m = train_crop_model(small, models=["random_forest"], cv_splits=2, stress_test=False, min_class_rows=30, save=True)
    sp = m["split"]
    assert sp["train_districts"] + sp["test_districts"] == small["district_key"].nunique()  # disjoint districts, none lost
    t = m["test_metrics"]
    assert 0 < t["accuracy"] <= 1 and t["top3_accuracy"] >= t["accuracy"]
    assert t["accuracy"] > m["baseline_test_metrics"]["accuracy"]
    pipe, meta = load_crop_model()
    row = pp.clean_dataset(small).iloc[0]
    vals = {f: row[f] for f in pp.RAW_MODEL_FEATURES}
    top = predict_topk(pipe, vals, 3)
    assert len(top) == 3 and abs(sum(x["probability"] for x in top)) <= 1.0 + 1e-9
    assert top[0]["probability"] >= top[1]["probability"] and top[0]["crop"] in meta["classes"]
    with pytest.raises(ValueError):
        predict_topk(pipe, {**vals, "humidity_pct": -5})


@needs_data
def test_rare_class_filter(small):
    d, info = pp.filter_rare_classes(pp.clean_dataset(small), 100)
    assert d["dominant_crop"].value_counts().min() >= 100
    assert info["rows_dropped"] + len(d) == len(small)


@pytest.mark.skipif(not settings.CLASSIC_DATASET_PATH.exists(), reason="no original dataset")
def test_classic_model():
    m = train_classic_model()
    assert m["metrics"]["accuracy"] > 0.9
    top = predict_classic(m, {"N": 90, "P": 42, "K": 43, "temperature": 21, "humidity": 82, "ph": 6.5, "rainfall": 203})
    assert top[0]["crop"] == "rice"


@pytest.mark.skipif(not settings.CROP_PIPELINE_PATH.exists(), reason="trained model not present")
def test_saved_model_loads_and_predicts():
    pipe, meta = load_crop_model()
    assert meta["model"] in candidate_models() and len(meta["classes"]) >= 20
    assert "season" in meta["raw_features"] and "dominant_crop" not in meta["raw_features"]
