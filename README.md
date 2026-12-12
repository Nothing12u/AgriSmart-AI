# 🌾 AgriSmart AI — Intelligent Agricultural Decision Support System

AI-powered smart agriculture and crop decision-support system (final-year B.Tech CSE project). It extends the original
**Crop-Recommendation-System** (N, P, K + climate → 22 crops; the original notebooks, `data.csv` and `index.html` are preserved at the repository root)
into one integrated Streamlit application built on a real district-level dataset for India.

> **Important:** crop predictions estimate the crop that was *historically dominant by sown area* in a district and season. That is not proof of the best,
> most profitable or highest-yielding crop, and district-level data are not farm-plot measurements. Always confirm decisions with local agricultural experts.

## Modules
| Page | What it does | Needs |
|---|---|---|
| Home Dashboard | Dataset stats, module status, model info, recent activity | – |
| Dataset Explorer | Filters, class balance, quality report, correlations, CSV export | dataset |
| Soil Intelligence | District soil (pH, N, SOC, CEC, texture, bulk density), percentile indicators, crop–soil context | dataset |
| Crop Recommendation | Top-3 district/season prediction with what-if editing; plus the original NPK model | dataset + model |
| Fertilizer Advisor | Cited soil-test rating rules → deficiency explanation, fertilizer types and comparison (no application rates) | – |
| Weather Intelligence | Live Open-Meteo current/forecast/ET₀ charts and agricultural interpretation | internet |
| Plant Disease Detection | Leaf image → CNN top-3 with symptoms/prevention (PlantVillage) | TensorFlow + model |
| AI Agricultural Assistant | RAG over PDFs/text with FAISS and numbered citations; refuses if documents lack the answer | index; LLM optional |
| Market Intelligence | Agmarknet-style price records: trends, market comparison, report download | imported CSV or API key |
| Model Evaluation / About | Metrics from real runs, methodology, limitations | – |

## Quick start (Windows PowerShell)
```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_datasets.py
python scripts/train_crop_model.py
streamlit run app.py
```
Full guide (disease model, assistant, deployment): [docs/INSTALLATION.md](docs/INSTALLATION.md). Configuration: [docs/API_CONFIGURATION.md](docs/API_CONFIGURATION.md).
The app starts even when the dataset, models, API keys or TensorFlow are missing, and tells you exactly what to run.

## Results (from executed runs)
Crop model, evaluated on **districts never seen in training** (details, per-class table and confusion matrix in [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md)):

| Metric (held-out districts) | extra_trees | Majority baseline |
|---|---|---|
| Accuracy | 70.2% | 29.3% |
| Macro-F1 | 0.500 | 0.014 |
| Weighted-F1 | 0.700 | 0.133 |
| Top-3 accuracy | 90.6% | 45.9% |

Leave-state-out stress test: accuracy 51.9%, macro-F1 0.188. 32 crops modelled (31 rare crops excluded).

Plant disease CNN (PlantVillage, leaf-grouped held-out split, 11,227 of 54,305 images, 96 px, trained from scratch because ImageNet weights were unreachable): accuracy 76.8%, macro-F1 0.765, top-3 93.1%. Lab-image accuracy; expect lower in the field.

## Project layout
```
app.py                Streamlit entry point        config/       settings + fertilizer rules + disease info
modules/              one page per module           src/          data, models, services (no UI code)
scripts/              download / preprocess / train / evaluate / build RAG index
tests/                pytest suite (unit + Streamlit AppTest)   docs/   architecture, method, report, results
knowledge_base/       project-authored starter notes for the assistant (with provenance in sources.json)
```
Documentation: [Architecture](docs/SYSTEM_ARCHITECTURE.md) · [Dataset & method](docs/DATASET_AND_METHOD.md) · [Evaluation](docs/MODEL_EVALUATION.md) · [Project report](docs/PROJECT_REPORT.md)

## Honest limitations
- Held-out-district accuracy is far below what a random split would show, and predicting for entirely unseen *states* is much weaker (see evaluation).
- No phosphorus/potassium in the district dataset; SoilGrids total nitrogen ≠ Soil Health Card available nitrogen. The fertilizer module uses your own soil-test values and gives no application rates.
- Weather and market integrations were built against the providers' documented formats but could not be reached from the development sandbox; they are covered by mocked tests only. Verify them on your machine (docs/API_CONFIGURATION.md).
- Disease accuracy is on PlantVillage lab-style images and overstates field performance; results are preliminary.
- Model binaries and datasets are git-ignored; regenerate them with the scripts.

## Project history
This repository began as *Crop-Fertiliser-Recommendation-System* (Edunet project). Its original README line is kept here for provenance:

```
# Crop-Fertiliser-Recommendation-System-
#edunet
```

## Licence and credits
Code: MIT ([LICENSE](LICENSE)). Data: India District Crop Dataset (CC BY 4.0), PlantVillage (CC BY-SA 3.0), Open-Meteo, TNAU Agritech Portal soil-test chart. Author: Anwar Basha Shaik.
