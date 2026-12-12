#!/usr/bin/env python
"""Render docs/MODEL_EVALUATION.md from the metrics JSON written by real training runs (no hand-typed numbers)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings  # noqa: E402


def pct(x):
    return f"{100 * x:.1f}%"


def crop_section(m: dict) -> list[str]:
    t, b, sp, c = m["test_metrics"], m["baseline_test_metrics"], m["split"], m["classes"]
    L = ["## 1. Crop recommendation model (district level)", "",
         f"Generated from `docs/results/crop_model_metrics.json` (trained {m['created_utc']}, seed {sp['seed']}, best model: **{m['best_model']}**).", "",
         f"- Target: `{m['target']}` (largest sown area in district-year-season; not an optimal-crop label).",
         f"- Split: {sp['method']}; train {sp['train_rows']:,} rows / {sp['train_districts']} districts; test {sp['test_rows']:,} rows / {sp['test_districts']} unseen districts.",
         f"- Classes modelled: {c['classes_kept']}; excluded {c['classes_dropped']} crops with < {c['min_rows']} rows ({c['rows_dropped']:,} rows, {c['rows_dropped_pct']:.2f}%).", "",
         "### Held-out test districts", "", "| Metric | Model | Majority-class baseline |", "|---|---|---|"]
    for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "top3_accuracy"):
        L.append(f"| {k} | {t[k]:.4f} | {b[k]:.4f} |")
    L += ["", "### Model comparison: grouped 5-fold CV by district (training split)", "", "| Model | Accuracy | Macro-F1 | Weighted-F1 | Top-3 |", "|---|---|---|---|---|"]
    for n, cv in m["cv_by_district_on_train"].items():
        if cv:
            L.append(f"| {n} | {cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f} | {cv['macro_f1_mean']:.4f} | {cv['weighted_f1_mean']:.4f} | {cv['top3_accuracy_mean']:.4f} |")
    s = m.get("stress_test_leave_state_out")
    if s:
        L += ["", "### Stress test: leave-state-out (5 folds, best model)", "",
              f"Accuracy {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f}; macro-F1 {s['macro_f1_mean']:.4f}; top-3 {s['top3_accuracy_mean']:.4f}. "
              "Predicting for states never seen in training is substantially harder than for unseen districts of seen states."]
    pc = sorted(m["per_class"].items(), key=lambda kv: -kv[1]["f1"])
    L += ["", "### Per-class F1 (held-out districts)", "", "| Crop | F1 | Precision | Recall | Test support |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['f1']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} | {v['support']} |" for k, v in pc]
    L += ["", "### Permutation importance (top 10, accuracy drop)", "", "| Feature | Importance |", "|---|---|"]
    L += [f"| {d['feature']} | {d['importance']:.4f} |" for d in m["permutation_importance"][:10]]
    L += ["", "Full confusion matrix: `docs/results/crop_confusion_matrix.csv`. Probabilities are model scores and are not calibrated."]
    return L


def disease_section(m: dict) -> list[str]:
    t = m["test_metrics"]
    L = ["", "## 2. Plant disease model (PlantVillage)", "",
         f"Generated from `docs/results/disease_model_metrics.json` (trained {m['created_utc']}).", "",
         f"- Backbone: {m['backbone']}; ImageNet-pretrained: **{m['imagenet_pretrained']}**; input {m['image_size']}px; epochs run: {m['epochs_run']}.",
         f"- Images: {m['images_used']:,} used of {m['images_available']:,} available (cap {m['max_per_class']} per class); splits {m['split_sizes']}.",
         f"- Leakage control: {m['grouping']}.", "",
         "| Metric | Value |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in t.items()]
    worst = sorted(m["per_class"].items(), key=lambda kv: kv[1]["f1"])[:5]
    L += ["", "Weakest classes (F1): " + ", ".join(f"{k} ({v['f1']:.2f})" for k, v in worst), "", f"> {m['caveat']}"]
    return L


if __name__ == "__main__":
    out = ["# Model Evaluation", "", "All figures below are produced by executed training runs; none are hand-written.", ""]
    cm, dm = settings.CROP_METRICS_PATH, settings.RESULTS_DIR / "disease_model_metrics.json"
    out += crop_section(json.loads(cm.read_text())) if cm.exists() else ["No crop model metrics found. Run `python scripts/train_crop_model.py`."]
    out += disease_section(json.loads(dm.read_text())) if dm.exists() else ["", "## 2. Plant disease model", "", "Not trained yet. See docs/INSTALLATION.md."]
    (settings.ROOT / "docs" / "MODEL_EVALUATION.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("Wrote docs/MODEL_EVALUATION.md")
