"""Transparent fertilizer advisory rules engine (independent from the crop prediction model).

Data sources: ``config/fertilizer_rules.json`` (rating limits cited from TNAU's soil test rating
chart; standard commercial fertilizer grades). The engine classifies soil-test values and
suggests *fertilizer types*; it deliberately does NOT output kg/ha application rates because
reliable rates depend on crop, variety, yield target, soil test method and state guidelines.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from config import settings

NUTRIENTS = ("N", "P", "K")
_NUTRIENT_KEY = {"N": "available_n_kg_ha", "P": "available_p_kg_ha", "K": "available_k_kg_ha"}
_NAMES = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium"}


@lru_cache(maxsize=1)
def load_rules() -> dict:
    return json.loads(settings.FERTILIZER_RULES_PATH.read_text(encoding="utf-8"))


def classify_nutrient(nutrient: str, value: float, rules: dict | None = None) -> str:
    rules = rules or load_rules()
    if nutrient not in NUTRIENTS:
        raise ValueError(f"Unknown nutrient {nutrient!r}")
    if value is None or not np.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {nutrient} value: {value!r}")
    lim = rules["rating_profile"][_NUTRIENT_KEY[nutrient]]
    if value < lim["low_below"]:
        return "Low"
    if value > lim["high_above"]:
        return "High"
    return "Medium"


def classify_ph(ph: float, rules: dict | None = None) -> str:
    rules = rules or load_rules()
    if ph is None or not np.isfinite(ph) or not (0 < ph < 14):
        raise ValueError(f"Invalid pH: {ph!r}")
    lim = rules["rating_profile"]["ph"]
    return "acidic" if ph < lim["acidic_below"] else "alkaline" if ph > lim["alkaline_above"] else "normal"


def _crop_key(crop: str) -> str:
    return (crop or "").strip().lower()


def is_nitrogen_fixing(crop: str, rules: dict | None = None) -> bool:
    return _crop_key(crop) in (rules or load_rules())["nitrogen_fixing_crops"]


def is_chloride_sensitive(crop: str, rules: dict | None = None) -> bool:
    return _crop_key(crop) in (rules or load_rules())["chloride_sensitive_crops"]


def _by_name(rules: dict) -> dict:
    return {f["name"]: f for f in rules["fertilizers"]}


def recommend(crop: str, ph: float, n: float, p: float, k: float, soil_type: str = "loam",
              rules: dict | None = None) -> dict:
    """Return statuses, deficiency explanations, fertilizer options and general guidance.

    ``n``, ``p``, ``k`` are *available* nutrient values in kg/ha from a soil test / Soil Health Card.
    """
    rules = rules or load_rules()
    if soil_type not in rules["soil_type_notes"]:
        raise ValueError(f"soil_type must be one of {list(rules['soil_type_notes'])}")
    if not crop or not crop.strip():
        raise ValueError("A crop must be selected")
    status = {nu: classify_nutrient(nu, v, rules) for nu, v in zip(NUTRIENTS, (n, p, k))}
    ph_status = classify_ph(ph, rules)
    fert = _by_name(rules)
    legume = is_nitrogen_fixing(crop, rules)
    cl_sens = is_chloride_sensitive(crop, rules)

    explanations, picks, cautions = [], [], []
    for nu in NUTRIENTS:
        st = status[nu]
        if st == "Low":
            explanations.append(f"{_NAMES[nu]} is LOW in the soil test ({dict(zip(NUTRIENTS, (n, p, k)))[nu]:g} kg/ha): "
                                f"a crop response to supplied {_NAMES[nu].lower()} is more likely than at medium or high levels.")
        elif st == "High":
            explanations.append(f"{_NAMES[nu]} is HIGH: additional {_NAMES[nu].lower()} is unlikely to be needed beyond what local guidelines advise; "
                                "excess can waste money and cause losses.")
        else:
            explanations.append(f"{_NAMES[nu]} is MEDIUM: maintenance-level supply is usually considered.")

    low = [nu for nu in NUTRIENTS if status[nu] == "Low"]
    if legume and "N" in low:
        cautions.append(f"{crop} is a legume that fixes part of its own nitrogen; a low soil-N rating usually calls for "
                        "only a small starter dose and seed inoculation, not a full N programme (confirm locally).")
    n_needed = "N" in low and not legume
    if len(low) >= 2 and ("P" in low and "K" in low):
        picks += ["NPK complex 10-26-26", "NPK complex 12-32-16"]
    if n_needed:
        picks += ["Urea", "Ammonium sulphate"] if ph_status == "alkaline" else ["Urea"]
    if "P" in low and "NPK complex 10-26-26" not in picks:
        picks += ["Single super phosphate (SSP)", "Diammonium phosphate (DAP)"]
    if "K" in low and "NPK complex 10-26-26" not in picks:
        picks += ["Sulphate of potash (SOP)"] if cl_sens else ["Muriate of potash (MOP)"]
    if cl_sens and "K" in low:
        cautions.append(f"{crop} is commonly listed as chloride-sensitive: a chloride-free potassium source (SOP) is preferred over MOP.")
    if not low:
        picks.append("Farmyard manure / compost")
        explanations.append("No macronutrient is rated low, so a fertilizer-type recommendation is not triggered; "
                            "organic matter and balanced maintenance dosing per local guidelines are the usual focus.")
    picks = list(dict.fromkeys(picks))
    options = [{"name": f["name"], "grade": f["grade"], "supplies": ", ".join(f["supplies"]), "notes": f["notes"]}
               for f in (fert[x] for x in picks)]

    guidance = [
        rules["soil_type_notes"][soil_type],
        rules["ph_notes"][ph_status],
        "Apply phosphorus and potassium sources as a basal application incorporated into the soil; split nitrogen "
        "across growth stages rather than applying all at once.",
        "Avoid applying fertilizer immediately before heavy rain or on waterlogged fields.",
        "Take crop-wise recommended doses from your state's package of practices / Soil Health Card advisory, "
        "and adjust them using the soil-test classes shown here.",
    ]
    return {
        "crop": crop, "soil_type": soil_type, "ph": ph, "ph_status": ph_status,
        "status": status, "explanations": explanations, "fertilizer_options": options,
        "guidance": guidance, "cautions": cautions,
        "sources": rules["sources"], "rating_profile": rules["rating_profile"]["name"],
        "disclaimer": "No application rates are generated. Validate with a soil test and local agricultural guidance.",
    }


def comparison_table(rules: dict | None = None) -> pd.DataFrame:
    rules = rules or load_rules()
    rows = []
    for f in rules["fertilizers"]:
        rows.append({"Fertilizer": f["name"], "Grade (N-P2O5-K2O)": f["grade"], "Supplies": ", ".join(f["supplies"]),
                     "N %": f["N"], "P2O5 %": f["P2O5"], "K2O %": f["K2O"], "Notes": f["notes"]})
    return pd.DataFrame(rows)


def reference_ranges_from_classic(df: pd.DataFrame) -> pd.DataFrame:
    """Per-crop N/P/K quartiles from the repository's ORIGINAL dataset (context only).

    The original dataset's provenance, units and soil-test method are undocumented, so these are
    NOT agronomic standards and are not used in the recommendation logic.
    """
    g = df.groupby("label")[["N", "P", "K"]].quantile([0.25, 0.5, 0.75]).unstack()
    g.columns = [f"{nu}_{int(q * 100)}" for nu, q in g.columns]
    return g.reset_index().rename(columns={"label": "crop"})
