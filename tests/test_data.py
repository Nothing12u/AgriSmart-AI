import pandas as pd
import pytest

from config import settings
from src.data_loader import (DatasetMissingError, data_quality_report, load_classic_dataset, load_district_dataset,
                             validate_district_dataset)
from src.feature_engineering import ph_class, usda_texture_class

pytestmark = pytest.mark.skipif(not settings.DISTRICT_DATASET_PATH.exists(), reason="district dataset not downloaded")


@pytest.fixture(scope="module")
def df():
    return load_district_dataset()


def test_schema_and_expected_shape(df):
    rep = validate_district_dataset(df)
    assert rep.ok, rep.errors
    assert df.shape == (34903, 48)
    assert rep.stats["districts"] == 652 and rep.stats["states"] == 34 and rep.stats["seasons"] == 6
    assert rep.stats["classes"] == 63 and rep.stats["years"] == [1997, 2015]


def test_quality_report_flags_imbalance(df):
    q = data_quality_report(df)
    assert q["duplicates"] == 0
    assert q["imbalance_ratio_max_min"] > 100 and q["classes_below_100_rows"] > 20


def test_validation_detects_problems(df):
    assert not validate_district_dataset(df.drop(columns=["soil_ph_h2o_0_30cm"])).ok
    bad = df.copy(); bad.loc[0, "dominant_crop"] = None
    assert not validate_district_dataset(bad).ok
    assert not validate_district_dataset(df.iloc[0:0]).ok


def test_missing_dataset_message(tmp_path):
    with pytest.raises(DatasetMissingError, match="download_datasets"):
        load_district_dataset(tmp_path / "nope.csv")


def test_classic_dataset_preserved():
    c = load_classic_dataset()
    assert c.shape == (2200, 8) and c["label"].nunique() == 22


def test_texture_classes():
    assert usda_texture_class(90, 5, 5) == "Sand"
    assert usda_texture_class(40, 40, 20) == "Loam"
    assert usda_texture_class(20, 20, 60) == "Clay"
    assert usda_texture_class(10, 80, 10) == "Silt" or usda_texture_class(10, 80, 10) == "Silt loam"
    assert usda_texture_class(None, 1, 1) is None


def test_ph_class():
    assert ph_class(5.0) == "Very strongly acid" and ph_class(7.0) == "Neutral" and ph_class(8.7) == "Strongly alkaline"
    assert ph_class(float("nan")) is None
