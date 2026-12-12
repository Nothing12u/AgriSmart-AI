"""District-level crop model: training, group-wise evaluation, persistence and prediction.

Design notes (see docs/DATASET_AND_METHOD.md):
* Target = ``dominant_crop`` (largest sown area in a district-year-season). Not "optimal crop".
* Predictors = season + elevation + 0-30 cm soil + season/annual climate (+2 engineered features).
  Target-derived columns, location identifiers and year are excluded.
* Soil is static per district, so a random split lets the model memorise districts. The held-out
  test set and all cross-validation therefore use groups = ``district_key``. A leave-state-out
  stress test reports the harder geographic-transfer case.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from config import settings
from src.data_loader import GROUP, TARGET, load_district_dataset
from src.feature_engineering import add_engineered_features
from src.preprocessing import (BASE_NUMERIC_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                               RAW_MODEL_FEATURES, build_preprocessor, build_xy, clean_dataset,
                               filter_rare_classes, validate_crop_input)
from src.utils import get_logger, sha256_file

log = get_logger("crop_model")


class ModelMissingError(FileNotFoundError):
    """Raised when no trained crop model exists; message explains how to create one."""


def candidate_models(seed: int = settings.SEED, n_jobs: int = -1) -> dict:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=n_jobs, random_state=seed),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=n_jobs, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.08, max_leaf_nodes=31, class_weight="balanced",
            early_stopping=True, validation_fraction=0.1, random_state=seed),
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
    }


def make_pipeline(name: str, seed: int = settings.SEED, n_jobs: int = -1) -> Pipeline:
    return Pipeline([
        ("features", FunctionTransformer(add_engineered_features, validate=False)),
        ("prep", build_preprocessor()),
        ("clf", candidate_models(seed, n_jobs)[name]),
    ])


# ------------------------------------------------------------------ metrics
def topk_accuracy(y_true, proba: np.ndarray, classes: np.ndarray, k: int = 3) -> float:
    k = min(k, proba.shape[1])
    top = np.argsort(proba, axis=1)[:, -k:]
    y_true = np.asarray(y_true)
    return float(np.mean([y_true[i] in set(classes[top[i]]) for i in range(len(y_true))]))


def score(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    proba = pipe.predict_proba(X)
    classes = pipe.classes_ if hasattr(pipe, "classes_") else pipe[-1].classes_
    pred = classes[np.argmax(proba, axis=1)]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "top3_accuracy": topk_accuracy(y, proba, classes, 3),
    }


def grouped_cv(name: str, X, y, groups, n_splits: int = 5, seed: int = settings.SEED) -> dict:
    folds = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        pipe = make_pipeline(name, seed).fit(X.iloc[tr], y.iloc[tr])
        folds.append(score(pipe, X.iloc[te], y.iloc[te]))
    out = {"n_splits": n_splits, "folds": folds}
    for m in folds[0]:
        vals = [f[m] for f in folds]
        out[f"{m}_mean"], out[f"{m}_std"] = float(np.mean(vals)), float(np.std(vals))
    return out


# ------------------------------------------------------------------ training
def train_crop_model(df: pd.DataFrame | None = None, *, models: list[str] | None = None,
                     min_class_rows: int = settings.MIN_CLASS_ROWS, test_size: float = 0.2,
                     cv_splits: int = 5, stress_test: bool = True, seed: int = settings.SEED,
                     save: bool = True, progress: Callable[[str], None] | None = None,
                     dataset_path=None) -> dict:
    """Run the full pipeline and (optionally) save artifacts. Returns the metrics dict."""
    say = progress or (lambda m: log.info(m))
    t0 = time.time()
    if df is None:
        df = load_district_dataset(dataset_path)
    raw_rows = len(df)
    df = clean_dataset(df)
    df, class_info = filter_rare_classes(df, min_class_rows)
    X, y, groups = build_xy(df)
    say(f"Modelling {len(df):,} rows, {y.nunique()} crops, {groups.nunique()} districts "
        f"(dropped {class_info['classes_dropped']} rare crops = {class_info['rows_dropped_pct']:.2f}% of rows)")

    # Held-out test set: whole districts never seen in training.
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    Xtr, Xte, ytr, yte = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    gtr, gte = groups.iloc[tr_idx], groups.iloc[te_idx]
    assert set(gtr).isdisjoint(set(gte)), "district leakage between train and test"
    say(f"Train {len(Xtr):,} rows / {gtr.nunique()} districts; test {len(Xte):,} rows / {gte.nunique()} districts")

    names = models or ["majority_baseline", "random_forest", "extra_trees", "hist_gradient_boosting"]
    comparison = {}
    for n in names:
        say(f"Grouped {cv_splits}-fold CV (by district): {n}")
        comparison[n] = grouped_cv(n, Xtr, ytr, gtr, cv_splits, seed) if cv_splits > 1 else {}
    candidates = [n for n in names if n != "majority_baseline"]
    if not candidates:
        raise ValueError("Need at least one non-baseline model")
    best = max(candidates, key=lambda n: comparison[n].get("macro_f1_mean", 0)) if cv_splits > 1 else candidates[0]
    say(f"Best by CV macro-F1: {best}; refitting on full training split")

    pipe = make_pipeline(best, seed).fit(Xtr, ytr)
    classes = pipe[-1].classes_
    proba = pipe.predict_proba(Xte)
    pred = classes[np.argmax(proba, axis=1)]
    test = score(pipe, Xte, yte)
    labels = list(classes)
    rep = classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0)
    per_class = {c: {"precision": rep[c]["precision"], "recall": rep[c]["recall"],
                     "f1": rep[c]["f1-score"], "support": int(rep[c]["support"]),
                     "train_rows": int((ytr == c).sum())} for c in labels}
    cm = confusion_matrix(yte, pred, labels=labels)

    baseline_pipe = make_pipeline("majority_baseline", seed).fit(Xtr, ytr)
    baseline_test = score(baseline_pipe, Xte, yte)

    say("Permutation importance on held-out districts")
    sub = Xte.sample(min(3000, len(Xte)), random_state=seed)
    pi = permutation_importance(pipe, sub, yte.loc[sub.index], n_repeats=3, random_state=seed,
                                scoring="accuracy", n_jobs=1)
    importance = sorted(({"feature": f, "importance": float(m), "std": float(s)}
                         for f, m, s in zip(RAW_MODEL_FEATURES, pi.importances_mean, pi.importances_std)),
                        key=lambda d: -d["importance"])

    stress = None
    if stress_test:
        say("Leave-state-out stress test (5 folds, groups = state)")
        states = df["state"].astype(str).reset_index(drop=True)
        stress = grouped_cv(best, X, y, states, 5, seed)

    metrics = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model": best,
        "target": TARGET,
        "split": {"method": "GroupShuffleSplit by district_key", "test_size": test_size, "seed": seed,
                  "train_rows": int(len(Xtr)), "test_rows": int(len(Xte)),
                  "train_districts": int(gtr.nunique()), "test_districts": int(gte.nunique())},
        "classes": class_info | {"modelled_classes": labels},
        "cv_by_district_on_train": comparison,
        "test_metrics": test,
        "baseline_test_metrics": baseline_test,
        "stress_test_leave_state_out": stress,
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
        "permutation_importance": importance,
        "notes": ["Probabilities are model scores and are not calibrated.",
                  "Test set contains only districts unseen in training."],
    }

    ranges = {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
              for c in BASE_NUMERIC_FEATURES}
    meta = {
        "created_utc": metrics["created_utc"], "model": best, "classes": labels,
        "raw_features": RAW_MODEL_FEATURES, "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES, "seasons": sorted(X["season"].unique().tolist()),
        "training_ranges": ranges, "seed": seed, "rows_in_source": raw_rows,
        "dataset_sha256": sha256_file(settings.DISTRICT_DATASET_PATH) if settings.DISTRICT_DATASET_PATH.exists() else None,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "train_seconds": round(time.time() - t0, 1),
        "trained_on": "train split only (the same model that produced the reported test metrics)",
    }
    metrics["metadata"] = {k: meta[k] for k in ("model", "seed", "versions", "train_seconds", "dataset_sha256")}

    if save:
        settings.ensure_dirs()
        joblib.dump(pipe, settings.CROP_PIPELINE_PATH, compress=3)
        settings.CROP_METADATA_PATH.write_text(json.dumps(meta, indent=2))
        settings.CROP_METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(settings.RESULTS_DIR / "crop_confusion_matrix.csv")
        pd.DataFrame(per_class).T.rename_axis("crop").to_csv(settings.RESULTS_DIR / "crop_per_class_metrics.csv")
        say(f"Saved model to {settings.CROP_PIPELINE_PATH}")
    say(f"Done in {time.time() - t0:.0f}s. Test accuracy={test['accuracy']:.3f}, macro-F1={test['macro_f1']:.3f}, "
        f"top-3={test['top3_accuracy']:.3f}")
    return metrics


# ------------------------------------------------------------------ loading / prediction
def crop_model_available() -> bool:
    return settings.CROP_PIPELINE_PATH.exists() and settings.CROP_METADATA_PATH.exists()


def load_crop_model():
    if not crop_model_available():
        raise ModelMissingError(
            "No trained crop model found. Run:\n  python scripts/download_datasets.py\n"
            "  python scripts/train_crop_model.py\n(or use the Train button on the Crop Recommendation page).")
    pipe = joblib.load(settings.CROP_PIPELINE_PATH)
    meta = json.loads(settings.CROP_METADATA_PATH.read_text())
    return pipe, meta


def load_crop_metrics() -> dict | None:
    if settings.CROP_METRICS_PATH.exists():
        return json.loads(settings.CROP_METRICS_PATH.read_text())
    return None


def predict_topk(pipe: Pipeline, values: dict, k: int = 3) -> list[dict]:
    """Validate ``values`` and return the top-k crops with model scores (uncalibrated)."""
    obj, errors, _ = validate_crop_input(values)
    if errors:
        raise ValueError("Invalid input: " + "; ".join(errors))
    row = pd.DataFrame([obj.model_dump()])[RAW_MODEL_FEATURES]
    proba = pipe.predict_proba(row)[0]
    classes = pipe[-1].classes_
    order = np.argsort(proba)[::-1][:k]
    return [{"crop": str(classes[i]), "probability": float(proba[i])} for i in order]


# ------------------------------------------------------------------ original NPK model (preserved extension)
def train_classic_model(df: pd.DataFrame | None = None, seed: int = settings.SEED) -> dict:
    """Random Forest on the ORIGINAL repository dataset (N, P, K, temperature, humidity, pH, rainfall).

    Uses a stratified random split, which is optimistic (rows are independent samples of 22 crops under
    unknown collection conditions). Reported as a faithful reproduction of the original project, not as
    evidence of field accuracy.
    """
    from sklearn.model_selection import train_test_split

    from src.data_loader import load_classic_dataset

    df = load_classic_dataset() if df is None else df
    feats = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    X, y = df[feats], df["label"].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    pipe = Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1))]).fit(Xtr, ytr)
    classes = pipe[-1].classes_
    proba = pipe.predict_proba(Xte)
    pred = classes[proba.argmax(1)]
    return {"pipeline": pipe, "features": feats, "ranges": {f: (float(X[f].min()), float(X[f].max())) for f in feats},
            "metrics": {"accuracy": float(accuracy_score(yte, pred)), "macro_f1": float(f1_score(yte, pred, average="macro")),
                        "top3_accuracy": topk_accuracy(yte, proba, classes, 3), "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
                        "split": "stratified random 80/20 (optimistic)"}}


def predict_classic(model: dict, values: dict, k: int = 3) -> list[dict]:
    row = pd.DataFrame([{f: float(values[f]) for f in model["features"]}])
    proba = model["pipeline"].predict_proba(row)[0]
    classes = model["pipeline"][-1].classes_
    return [{"crop": str(classes[i]), "probability": float(proba[i])} for i in np.argsort(proba)[::-1][:k]]
