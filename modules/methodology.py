"""About and Methodology."""
from __future__ import annotations

import streamlit as st

from src.ui import page_title
from src.utils import DISCLAIMERS


def render() -> None:
    page_title("About and Methodology", "AgriSmart AI — AI-powered smart agriculture and crop decision support (B.Tech CSE project).")
    st.markdown("""
**Purpose.** Extend the original crop-recommendation project (22 crops from N, P, K and climate) into a district-level decision-support system
built on a real, documented dataset, with soil, fertilizer, weather, disease, document-grounded Q&A and market modules.

### Crop model methodology
1. **Data:** India District Crop Dataset 1997–2015 (34,903 district-year-season rows). Target `dominant_crop` = largest sown area.
2. **Predictors:** season, elevation, 0–30 cm SoilGrids soil, season and annual climate, two engineered features (temperature range, season rainfall share).
3. **Excluded:** target-derived columns (dominant share/yield, top-3 crops, total area, crop counts), year, district/state identifiers, coordinates.
4. **Imbalance:** crops with fewer than 100 rows excluded (reported); class-weighted learners.
5. **Validation:** held-out *districts* (GroupShuffleSplit), grouped 5-fold CV, leave-state-out stress test; seed 42.
6. **Models compared:** Random Forest, Extra Trees, HistGradientBoosting and a majority-class baseline.

### Other modules
- **Fertilizer:** transparent rules from a cited soil-test rating chart (TNAU); fertilizer *types*, never application rates.
- **Weather:** Open-Meteo live API; rule-based agricultural reading.
- **Disease:** CNN on PlantVillage with leaf-grouped, class-stratified splits.
- **Assistant:** TF-IDF embeddings + FAISS retrieval; optional LLM; refuses when documents lack the answer.
- **Market:** imported or API-fetched official records; trend and comparison are descriptive.

### Limitations
""")
    for k in ("crop", "soil", "fertilizer", "weather", "disease", "market", "rag"):
        st.markdown(f"- **{k.title()}:** {DISCLAIMERS[k]}")
    st.markdown("""
- Phosphorus and potassium are absent from the district dataset; the fertilizer module therefore takes your soil-test values.
- Districts changed after 2015; boundaries come from the dataset's own mapping.

### References and data sources
- India District Crop Dataset (priyanshupriyank04/india-district-crop-dataset), CC BY 4.0.
- Poggio et al. (2021) SoilGrids 2.0, *SOIL* 7. · NASA POWER climatology.
- Hughes & Salathé (2015), PlantVillage; Mohanty, Hughes & Salathé (2016), *Frontiers in Plant Science*.
- Open-Meteo (open-meteo.com). · TNAU Agritech Portal soil test rating chart.
""")
