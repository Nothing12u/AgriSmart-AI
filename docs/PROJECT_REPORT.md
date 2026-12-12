# AgriSmart AI — Project Report
*AI-Powered Smart Agriculture and Crop Decision Support System. Final-year B.Tech CSE project, Anwar Basha Shaik.*

> Numbers in sections 11, 13 and 16 are copied from executed runs (`docs/results/*.json`). Statements about expected benefits are labelled as expectations.

## 1. Abstract
AgriSmart AI extends a basic NPK-based crop recommender into an integrated Streamlit decision-support system. Its primary module predicts the historically dominant crop for an Indian district and season from soil and climate using a 34,903-row dataset, evaluated on whole districts unseen in training. Supporting modules provide soil analysis, rule-based fertilizer guidance, live weather, CNN-based leaf-disease detection, a citation-grounded retrieval-augmented assistant and market-price analytics. On held-out districts the best crop model (extra_trees) reaches 70.2% accuracy, 0.50 macro-F1 and 90.6% top-3 accuracy; the disease model reaches 76.8% accuracy on a leaf-grouped PlantVillage test split.

## 2. Problem statement
Farmers and advisers must choose crops and inputs using fragmented information: soil, climate, disease symptoms, prices and guidelines. The original project recommended crops from seven numeric inputs, with random-split evaluation and no regional grounding, which overstates real-world usefulness.

## 3. Objectives
1. Build a district-level crop model on real Indian data with leakage-free, geographically honest validation. 2. Provide soil, fertilizer, weather, disease, knowledge-assistant and market modules in one application. 3. State data limitations inside the application. 4. Keep it runnable on an ordinary Windows laptop without a GPU.

## 4. Existing system
The repository's original notebooks train classifiers on `data.csv` (2,200 rows, 22 crops; N, P, K, temperature, humidity, pH, rainfall) and a static `index.html`. Our reproduction (Original NPK tab) reaches high accuracy on a random split, which says little about unseen locations because the data's provenance and collection method are undocumented.

## 5. Proposed system
A modular Streamlit application (`app.py`, `modules/`, `src/`) with saved model artifacts, scripted data download/training, and tests. See `docs/SYSTEM_ARCHITECTURE.md`.

## 6. System architecture
Presentation (Streamlit pages) → services (`src/`) → data/artifacts (CSV, joblib, Keras, FAISS, SQLite) → external providers (Open-Meteo, data.gov.in, optional LLM). Diagrams: `docs/SYSTEM_ARCHITECTURE.md`.

## 7. Module descriptions
Soil Intelligence (properties, USDA texture, percentile indicators, crop–soil context); Crop Recommendation (what-if editing of a historical baseline, top-3 scores, historical context); Fertilizer Advisor (TNAU-based rating rules, fertilizer type options and comparison, no rates); Weather (Open-Meteo current/forecast/ET₀ and heuristics); Disease Detection (validated upload, OpenCV quality checks, CNN, symptoms/prevention); Assistant (TF-IDF + FAISS retrieval, optional LLM, citations, refusal); Market (import/API, trends, comparison, reports); Model Evaluation; Methodology.

## 8. Dataset description
India District Crop Dataset 1997–2015: 34,903 rows × 48 columns, 652 districts, 34 states/UTs, 6 seasons, 63 target classes; soil from SoilGrids 2.0, climate from gridded reanalysis, labels from DES statistics (details and licences in `docs/DATASET_AND_METHOD.md`). Rice is 30.3% of rows; after excluding classes with < 100 rows, 32 crops remain (1.81% of rows removed). Secondary: original `data.csv`, PlantVillage (54,305 images, 38 classes).

## 9. Data preprocessing methodology
Schema/range validation, whitespace normalisation, rare-class filtering (reported), in-pipeline median imputation and one-hot encoding, two engineered features, exclusion of target-derived columns, identifiers, year and coordinates (enforced by a test).

## 10. ML model methodology
Candidates: Random Forest, Extra Trees, HistGradientBoosting (class-weighted) and a majority baseline. Final test: `GroupShuffleSplit` by district (seed 42, 131 unseen districts). Selection: 5-fold `GroupKFold` by district on the training split by macro-F1. Stress test: leave-state-out. Permutation importance on held-out data.

## 11. Model evaluation (actual results)
Grouped 5-fold CV on the training split:

| Model | Accuracy | Macro-F1 | Top-3 |
|---|---|---|---|
| majority_baseline | 0.313 | 0.015 | 0.450 |
| random_forest | 0.702 | 0.477 | 0.899 |
| extra_trees | 0.701 | 0.496 | 0.901 |
| hist_gradient_boosting | 0.644 | 0.437 | 0.875 |

Held-out test districts (6,779 rows): accuracy 0.7025, balanced accuracy 0.5217, macro-F1 0.5002, weighted-F1 0.6998, top-3 0.9065; majority baseline accuracy 0.2930, macro-F1 0.0142.
Leave-state-out: accuracy 0.5195 ± 0.0887, macro-F1 0.1879.
Best classes by F1: Wheat (0.90), Jute (0.88), Rice (0.86), Soyabean (0.84), Bajra (0.72). Weakest (support ≥ 10): Garlic (0.18), Small millets (0.19), Tobacco (0.19), Onion (0.21), Sesamum (0.29).
Top permutation importances: season (0.384), rainfall_mm (0.024), temp_min_c (0.021), soil_coarse_frag_pct_0_30cm (0.014), soil_ph_h2o_0_30cm (0.012). Season is the strongest signal, as crop calendars differ between Kharif and Rabi. Full tables: `docs/MODEL_EVALUATION.md`.

## 12. RAG methodology
Ingestion of PDF/TXT/MD with per-file provenance (`sources.json`), 180-word page-aware chunks with 40-word overlap, TF-IDF (default, offline) or sentence-transformer embeddings, FAISS inner-product index, score threshold, LLM answer restricted to numbered passages with required citations, extractive fallback without a key, and a fixed refusal sentence when evidence is insufficient. The bundled knowledge base contains only project-authored notes grounded in the dataset card and the cited TNAU chart; ICAR or university PDFs must be added by the user after checking licences. Retrieval was checked on in-scope and out-of-scope questions (tests/test_rag.py); answer quality with an LLM was not evaluated.

## 13. Disease detection methodology and results
PlantVillage `raw/color`, class-stratified and leaf-grouped 60/20/20 split (union-find over `leaf-map.json` ids, which matched 41,111 images, plus identical-file hashes; 20,188 groups). CNN (small_cnn, 96 px, in-model augmentation, class weights, early stopping). Because ImageNet weights could not be downloaded in the training environment the network was trained from scratch on 11,227 images (cap 300/class), 14 epochs. Held-out test (2,248 images): accuracy 0.7678, macro-F1 0.7651, top-3 0.9315. Validation accuracy was still rising at the last epoch, so more data, higher resolution and pretrained weights are expected to help (expectation, not measured). PlantVillage photos are lab-style; field performance is expected to be lower.

## 14. Software and hardware requirements
Python 3.10–3.13; Streamlit, pandas, scikit-learn, Plotly, FAISS, Pillow/OpenCV, pypdf; optional TensorFlow. Any 4 GB RAM laptop for the core app; the saved crop model is ~150 MB. No GPU.

## 15. Installation guide
See `docs/INSTALLATION.md`.

## 16. Results and limitations
Actual: see sections 11 and 13. Verified by execution: dataset download and validation, crop training/loading/prediction, disease training and inference, RAG indexing/retrieval, fertilizer logic, upload validation, all Streamlit pages (AppTest), and a real Streamlit server health check. **Not verified against live services** (blocked network in the build environment): Open-Meteo, data.gov.in/Agmarknet, LLM providers, ImageNet weights, sentence-transformer embeddings; these are covered by mocked-HTTP tests only. Scientific limits: dominant crop ≠ optimal crop; district soil ≠ plot soil; SoilGrids N ≠ available N; no P/K in the dataset; a known performance drop for unseen states; uncalibrated scores.

## 17. Future enhancements
Calibrated probabilities; yield/profit-aware targets; state-wise models; pretrained or larger disease backbones with field images; ICAR/SAU document corpus with semantic embeddings and evaluation of answer faithfulness; validated price forecasting; regional language support; Soil Health Card data integration.

## 18. References
1. India District Crop Dataset, github.com/priyanshupriyank04/india-district-crop-dataset (CC BY 4.0).
2. Poggio, L. et al. (2021). SoilGrids 2.0. *SOIL* 7, 217–240.
3. Hughes, D. P. & Salathé, M. (2015). An open access repository of images on plant health. arXiv:1511.08060.
4. Mohanty, S. P., Hughes, D. P. & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Front. Plant Sci.* 7:1419.
5. Open-Meteo, open-meteo.com. 6. TNAU Agritech Portal, soil test rating chart, agritech.tnau.ac.in.
7. Pedregosa et al. (2011). Scikit-learn. *JMLR* 12. 8. Johnson, Douze & Jégou (2019). FAISS. *IEEE Trans. Big Data*.
