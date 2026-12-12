# Datasets and Method

## 1. Primary dataset: India District Crop Dataset 1997–2015
Source: https://github.com/priyanshupriyank04/india-district-crop-dataset (file `data/final/india_district_crop_dataset_1997_2015.csv`). Compiled data is CC BY 4.0; the crop-area labels originate from DES data on data.gov.in under the Government Open Data License – India.
Verified against the downloaded file: **34,903 rows × 48 columns, 652 `district_key`s, 34 states/UTs, 6 seasons, 63 target classes, years 1997–2015**,
no duplicate rows, no missing values in the model features, no missing targets. Everything matched its documentation. Download is scripted and idempotent.

Target `dominant_crop` = crop with the largest sown area in a district-year-season (plantation crops and aggregates excluded; paddy merged into rice).
**It is not an optimal, most profitable or highest-yield crop.** The 63 classes are strongly imbalanced (rice ≈ 30% of rows; many classes have < 30 rows).

### Data limitations (also shown in the app)
- Soil = SoilGrids 2.0 district means (1 km pixels). No P, K, EC or micronutrients; total N ≠ available N on a Soil Health Card; not farm-plot measurements.
- Climate = historical season/annual aggregates, not forecasts. Districts reflect the dataset's boundary mapping, which has changed since 2015.
- Labels reflect irrigation, prices and policy, not only agronomy.

## 2. Preprocessing
1. Whitespace normalisation of text columns (e.g. `Rapeseed &Mustard` → `Rapeseed & Mustard`); no values are imputed or invented outside the model pipeline.
2. Rare classes: crops with < 100 rows are excluded from the model (31 of 63 classes, 633 rows, 1.81%); reported in `docs/results/crop_model_metrics.json`.
3. In-pipeline median imputation (no missing values were present in the features, so it is a safeguard) and one-hot encoding of `season`.
4. Engineered features: temperature range, season-rainfall share of annual rainfall.

## 3. Leakage control
Excluded predictors: `dominant_crop`, `dominant_share`, `dominant_yield`, `top3_crops`, `crops_share_ge_10pct`, `n_crops`, `total_area_ha`; identifiers (`district_key`, `Dist_LGD`, `state`, `district`), `crop_year`,
coordinates; the near-duplicate 0–5 cm soil layer. `assert_no_leakage()` enforces this and a unit test checks it. Because soil is static per district, a random split would let a model memorise districts, so:
- final test = whole unseen districts (`GroupShuffleSplit`, seed 42);
- model selection = `GroupKFold` by district; 
- stress test = leave-state-out.

## 4. Models
Random Forest, Extra Trees, HistGradientBoosting (class-weighted) and a majority-class baseline; selection by grouped-CV macro-F1. XGBoost was not used: it adds an install risk on Windows without a demonstrated benefit here. Metrics are in `MODEL_EVALUATION.md`.

## 5. Secondary datasets
| Use | Dataset | Notes |
|---|---|---|
| Original project | `data.csv` (2,200 rows, 22 crops; N, P, K, temperature, humidity, pH, rainfall) | Preserved untouched. Provenance undocumented; used for the "Original NPK model" tab and context ranges only. |
| Fertilizer rules | TNAU soil-test rating chart + standard fertilizer grades | `config/fertilizer_rules.json`; thresholds were verified from the cited page. Other labs use different limits. |
| Disease images | PlantVillage (spMohanty/PlantVillage-Dataset, `raw/color`): 54,305 images, 38 classes | Licence stated on the dataset card as CC BY-SA 3.0. Lab-style images, so field accuracy is lower than reported test accuracy. Leaf grouping from the repository's `leaf-map.json`. |
| Weather | Open-Meteo | Live API. |
| Market | Agmarknet / data.gov.in exports | User-imported or API-fetched. |

## 6. Disease method
Class-stratified, leaf-grouped (union-find over `leaf-map.json` ids and identical file hashes) 60/20/20 split; CNN with in-model augmentation; class-weighted loss; early stopping on validation accuracy;
test set touched once. If ImageNet weights are reachable the MobileNetV2 option uses them, otherwise it trains from scratch and records that fact in the metrics.
