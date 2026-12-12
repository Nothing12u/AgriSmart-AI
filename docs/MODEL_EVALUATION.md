# Model Evaluation

All figures below are produced by executed training runs; none are hand-written.

## 1. Crop recommendation model (district level)

Generated from `docs/results/crop_model_metrics.json` (trained 2026-12-11T06:54:47+00:00, seed 42, best model: **extra_trees**).

- Target: `dominant_crop` (largest sown area in district-year-season; not an optimal-crop label).
- Split: GroupShuffleSplit by district_key; train 27,491 rows / 521 districts; test 6,779 rows / 131 unseen districts.
- Classes modelled: 32; excluded 31 crops with < 100 rows (633 rows, 1.81%).

### Held-out test districts

| Metric | Model | Majority-class baseline |
|---|---|---|
| accuracy | 0.7025 | 0.2930 |
| balanced_accuracy | 0.5217 | 0.0312 |
| macro_f1 | 0.5002 | 0.0142 |
| weighted_f1 | 0.6998 | 0.1328 |
| top3_accuracy | 0.9065 | 0.4588 |

### Model comparison: grouped 5-fold CV by district (training split)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Top-3 |
|---|---|---|---|---|
| majority_baseline | 0.3129 ± 0.0096 | 0.0150 | 0.1492 | 0.4498 |
| random_forest | 0.7015 ± 0.0134 | 0.4769 | 0.6863 | 0.8991 |
| extra_trees | 0.7014 ± 0.0100 | 0.4959 | 0.6941 | 0.9009 |
| hist_gradient_boosting | 0.6438 ± 0.0103 | 0.4370 | 0.6499 | 0.8752 |

### Stress test: leave-state-out (5 folds, best model)

Accuracy 0.5195 ± 0.0887; macro-F1 0.1879; top-3 0.7583. Predicting for states never seen in training is substantially harder than for unseen districts of seen states.

### Per-class F1 (held-out districts)

| Crop | F1 | Precision | Recall | Test support |
|---|---|---|---|---|
| Wheat | 0.897 | 0.880 | 0.914 | 1071 |
| Jute | 0.880 | 0.861 | 0.900 | 110 |
| Rice | 0.860 | 0.873 | 0.846 | 1986 |
| Soyabean | 0.840 | 0.929 | 0.767 | 103 |
| Bajra | 0.715 | 0.600 | 0.885 | 183 |
| Guar seed | 0.669 | 0.564 | 0.822 | 129 |
| Sugarcane | 0.663 | 0.634 | 0.694 | 553 |
| Groundnut | 0.647 | 0.739 | 0.575 | 153 |
| Khesari | 0.644 | 0.475 | 1.000 | 19 |
| Maize | 0.627 | 0.636 | 0.619 | 409 |
| Horse-gram | 0.622 | 0.560 | 0.700 | 40 |
| Cotton(lint) | 0.610 | 0.491 | 0.808 | 130 |
| Black pepper | 0.604 | 0.478 | 0.821 | 39 |
| Rapeseed & Mustard | 0.598 | 0.625 | 0.573 | 262 |
| Sunflower | 0.581 | 0.643 | 0.529 | 34 |
| Arhar/Tur | 0.541 | 0.538 | 0.544 | 90 |
| Moong(Green Gram) | 0.500 | 0.535 | 0.469 | 147 |
| Potato | 0.491 | 0.575 | 0.428 | 341 |
| Ragi | 0.467 | 0.714 | 0.347 | 101 |
| Dry chillies | 0.462 | 0.429 | 0.500 | 90 |
| Gram | 0.451 | 0.490 | 0.417 | 115 |
| Jowar | 0.418 | 0.460 | 0.382 | 136 |
| Coriander | 0.418 | 0.559 | 0.333 | 57 |
| Urad | 0.395 | 0.395 | 0.395 | 81 |
| Banana | 0.311 | 0.406 | 0.252 | 103 |
| Sesamum | 0.288 | 0.270 | 0.308 | 65 |
| Onion | 0.207 | 0.386 | 0.142 | 120 |
| Tobacco | 0.189 | 0.189 | 0.189 | 53 |
| Small millets | 0.188 | 0.231 | 0.158 | 19 |
| Garlic | 0.177 | 0.143 | 0.233 | 30 |
| Dry ginger | 0.050 | 0.030 | 0.143 | 7 |
| Tapioca | 0.000 | 0.000 | 0.000 | 3 |

### Permutation importance (top 10, accuracy drop)

| Feature | Importance |
|---|---|
| season | 0.3841 |
| rainfall_mm | 0.0236 |
| temp_min_c | 0.0206 |
| soil_coarse_frag_pct_0_30cm | 0.0141 |
| soil_ph_h2o_0_30cm | 0.0121 |
| temp_max_c | 0.0119 |
| soil_bulk_density_kg_dm3_0_30cm | 0.0118 |
| wind_m_s | 0.0114 |
| elevation_m | 0.0109 |
| humidity_pct | 0.0096 |

Full confusion matrix: `docs/results/crop_confusion_matrix.csv`. Probabilities are model scores and are not calibrated.

## 2. Plant disease model (PlantVillage)

Generated from `docs/results/disease_model_metrics.json` (trained 2026-12-12T04:50:58+00:00).

- Backbone: small_cnn; ImageNet-pretrained: **False**; input 96px; epochs run: 14.
- Images: 11,227 used of 54,305 available (cap 300 per class); splits {'test': 2248, 'train': 6731, 'val': 2248}.
- Leakage control: {'images': 54305, 'matched_to_leaf_map': 41111, 'duplicate_files_merged': 21, 'groups': 20188}.

| Metric | Value |
|---|---|
| accuracy | 0.7678 |
| macro_f1 | 0.7651 |
| weighted_f1 | 0.7696 |
| top3_accuracy | 0.9315 |

Weakest classes (F1): Potato___healthy (0.40), Tomato___Spider_mites Two-spotted_spider_mite (0.54), Apple___Apple_scab (0.57), Tomato___Target_Spot (0.57), Tomato___Late_blight (0.61)

> PlantVillage images are lab-style photos on plain backgrounds; accuracy here overstates field performance.
