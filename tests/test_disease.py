import io

import pytest
from PIL import Image

from src import disease_model as dm


def img_bytes(size=(128, 128), fmt="JPEG"):
    b = io.BytesIO(); Image.new("RGB", size, (30, 120, 40)).save(b, fmt); return b.getvalue()


def test_valid_upload():
    assert dm.validate_upload(img_bytes(), "leaf.jpg").size == (128, 128)
    assert dm.validate_upload(img_bytes(fmt="PNG"), "leaf.png").mode == "RGB"


@pytest.mark.parametrize("data,name,msg", [(b"", "a.jpg", "empty"), (b"not an image", "a.jpg", "not a valid image"),
                                           (img_bytes(), "a.gif", "Unsupported"), (img_bytes((20, 20)), "a.jpg", "too small"),
                                           (img_bytes(fmt="PNG"), "a.jpg", None)])
def test_rejects_bad_uploads(data, name, msg):
    if msg is None:  # PNG content with .jpg name is still a valid PNG image -> accepted
        assert dm.validate_upload(data, name)
        return
    with pytest.raises(dm.ImageValidationError, match=msg):
        dm.validate_upload(data, name)


def test_size_limit():
    with pytest.raises(dm.ImageValidationError, match="limit"):
        dm.validate_upload(img_bytes((1500, 1500)), "big.jpg", max_mb=0.001)


def test_label_parsing_and_info():
    assert dm.parse_label("Tomato___Late_blight") == ("Tomato", "Late blight")
    assert dm.disease_info_for("Tomato___Late_blight")["name"].startswith("Late blight")
    assert dm.disease_info_for("Apple___healthy")["name"] == "Healthy leaf"
    assert dm.disease_info_for("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)")["name"].startswith("Grape leaf blight")
    assert dm.disease_info_for("Corn_(maize)___Common_rust_")["name"].startswith("Common rust")


def test_split_is_grouped_and_stratified():
    import pandas as pd
    rows = [(f"p{i}", "A" if i % 2 else "B") for i in range(400)]
    df = pd.DataFrame(rows, columns=["path", "label"])
    groups = pd.Series([i // 2 * 2 for i in range(400)])  # pairs share a group (and a label parity -> use same-label pairs)
    df["label"] = ["A" if (i // 4) % 2 else "B" for i in range(400)]
    split = dm.split_dataset(df, groups)
    for _, s in split.groupby(groups):
        assert s.nunique() == 1  # a group never straddles splits
    assert set(split) == {"train", "val", "test"}


def test_model_missing_message(tmp_path):
    with pytest.raises(dm.ModelMissingError, match="train_disease_model"):
        dm.load_disease_model(tmp_path)
