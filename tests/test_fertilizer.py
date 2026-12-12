import pytest

from src import fertilizer_engine as fe


@pytest.mark.parametrize("nu,v,exp", [("N", 239, "Low"), ("N", 240, "Medium"), ("N", 480, "Medium"), ("N", 481, "High"),
                                       ("P", 10.9, "Low"), ("P", 22, "Medium"), ("P", 23, "High"), ("K", 109, "Low"), ("K", 281, "High")])
def test_thresholds(nu, v, exp):
    assert fe.classify_nutrient(nu, v) == exp


def test_ph_classes():
    assert fe.classify_ph(5.5) == "acidic" and fe.classify_ph(7) == "normal" and fe.classify_ph(9) == "alkaline"


@pytest.mark.parametrize("bad", [-1, float("nan"), None])
def test_invalid_values(bad):
    with pytest.raises(ValueError):
        fe.classify_nutrient("N", bad)
    with pytest.raises(ValueError):
        fe.classify_ph(20)


def test_all_low_suggests_complex_and_n():
    r = fe.recommend("Wheat", 7, 100, 5, 50)
    names = [o["name"] for o in r["fertilizer_options"]]
    assert "NPK complex 10-26-26" in names and "Urea" in names
    assert all(s == "Low" for s in r["status"].values())


def test_legume_caution_and_no_urea():
    r = fe.recommend("chickpea", 7, 100, 20, 200)
    assert "Urea" not in [o["name"] for o in r["fertilizer_options"]] and r["cautions"]


def test_chloride_sensitive_prefers_sop():
    names = [o["name"] for o in fe.recommend("Potato", 7, 300, 20, 50)["fertilizer_options"]]
    assert "Sulphate of potash (SOP)" in names and "Muriate of potash (MOP)" not in names


def test_all_high_no_fertilizer_trigger():
    r = fe.recommend("Rice", 7, 600, 30, 300)
    assert [o["name"] for o in r["fertilizer_options"]] == ["Farmyard manure / compost"]


def test_alkaline_prefers_ammonium_sulphate_and_no_rates():
    r = fe.recommend("Maize", 9.0, 100, 20, 200)
    assert "Ammonium sulphate" in [o["name"] for o in r["fertilizer_options"]]
    assert "kg/ha" not in " ".join(r["guidance"]).lower().replace("doses", "")  # no rates generated
    assert r["sources"]


def test_bad_inputs():
    with pytest.raises(ValueError):
        fe.recommend("", 7, 1, 1, 1)
    with pytest.raises(ValueError):
        fe.recommend("Rice", 7, 1, 1, 1, soil_type="rock")


def test_comparison_table():
    t = fe.comparison_table()
    assert {"Urea", "Diammonium phosphate (DAP)"} <= set(t["Fertilizer"]) and t.loc[t["Fertilizer"] == "Urea", "N %"].iloc[0] == 46
