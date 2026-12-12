"""Plant disease image classification (TensorFlow/Keras, optional dependency).

Dataset: PlantVillage (Hughes & Salathe 2015; Mohanty et al. 2016), 38 classes of lab-photographed
leaves. Leakage control: images of the same leaf are grouped using PlantVillage's own
``leaf-map.json`` when available, exact duplicate files are grouped by content hash, and the
train/validation/test split is stratified *by class* and *grouped by leaf*.

IMPORTANT: PlantVillage images are taken on plain backgrounds under controlled conditions, so
accuracy on this test set overstates performance on real field photos.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from config import settings
from src.utils import get_logger

log = get_logger("disease")
IMG_EXT = {".jpg", ".jpeg", ".png"}
Image.MAX_IMAGE_PIXELS = 50_000_000  # decompression-bomb guard


class ModelMissingError(FileNotFoundError):
    pass


class DependencyMissingError(ImportError):
    pass


class ImageValidationError(ValueError):
    pass


# ------------------------------------------------------------------ dataset utilities
def discover_images(root: Path) -> pd.DataFrame:
    root = Path(root)
    rows = [(str(p), p.parent.name) for p in sorted(root.rglob("*")) if p.suffix.lower() in IMG_EXT]
    if not rows:
        raise FileNotFoundError(f"No images found under {root}. See docs/DATASET_AND_METHOD.md (PlantVillage).")
    df = pd.DataFrame(rows, columns=["path", "label"])
    if df["label"].nunique() < 2:
        raise ValueError("Expected one sub-folder per class")
    return df


def _file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _leaf_key(filename: str) -> str:
    # '<uuid>___Com.G_TgS_FL 8360.JPG' -> 'com.g_tgs_fl 8360' (key format used by leaf-map.json)
    tail = filename.split("___", 1)[-1]
    return os.path.splitext(tail)[0].lower()


def assign_groups(df: pd.DataFrame, leaf_map_path: Path | None = None) -> tuple[pd.Series, dict]:
    """Union-find over (a) shared leaf ids from leaf-map.json and (b) identical file content."""
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    stats = {"images": len(df), "matched_to_leaf_map": 0, "duplicate_files_merged": 0}
    leaf_owner: dict[str, int] = {}
    if leaf_map_path and Path(leaf_map_path).exists():
        leaf_map = json.loads(Path(leaf_map_path).read_text())
        for i, p in enumerate(df["path"]):
            ids = leaf_map.get(_leaf_key(os.path.basename(p)))
            if ids:
                stats["matched_to_leaf_map"] += 1
                for leaf in ids:
                    if leaf in leaf_owner:
                        union(leaf_owner[leaf], i)
                    else:
                        leaf_owner[leaf] = i
    seen: dict[str, int] = {}
    for i, p in enumerate(df["path"]):
        h = _file_md5(p)
        if h in seen:
            union(seen[h], i)
            stats["duplicate_files_merged"] += 1
        else:
            seen[h] = i
    groups = pd.Series([find(i) for i in range(len(df))], index=df.index, name="group")
    stats["groups"] = int(groups.nunique())
    return groups, stats


def split_dataset(df: pd.DataFrame, groups: pd.Series, seed: int = settings.SEED) -> pd.Series:
    """Stratified-by-class, grouped-by-leaf 60/20/20 split -> 'train' | 'val' | 'test'."""
    from sklearn.model_selection import StratifiedGroupKFold

    folds = np.full(len(df), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(df, df["label"], groups)):
        folds[te] = k
    names = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
    out = pd.Series(names, index=df.index, name="split")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert set(groups[out == a]).isdisjoint(set(groups[out == b])), "leaf-group leakage between splits"
    return out


def parse_label(label: str) -> tuple[str, str]:
    plant, _, cond = label.partition("___")
    return plant.replace("_", " ").replace("(including sour)", "").strip(" ,"), cond.replace("_", " ").strip()


def disease_info_for(label: str) -> dict | None:
    info = json.loads(settings.DISEASE_INFO_PATH.read_text(encoding="utf-8"))
    cond = label.partition("___")[2].lower() or label.lower()
    keys = [("healthy", "healthy"), ("apple_scab", "apple_scab"), ("black_rot", "black_rot"), ("cedar_apple_rust", "cedar_apple_rust"),
            ("powdery_mildew", "powdery_mildew"), ("cercospora", "gray_leaf_spot"), ("gray_leaf_spot", "gray_leaf_spot"),
            ("common_rust", "common_rust"), ("northern_leaf_blight", "northern_leaf_blight"), ("esca", "esca"),
            ("isariopsis", "leaf_blight"), ("haunglongbing", "haunglongbing"), ("bacterial_spot", "bacterial_spot"),
            ("early_blight", "early_blight"), ("late_blight", "late_blight"), ("leaf_scorch", "leaf_scorch"),
            ("leaf_mold", "leaf_mold"), ("septoria", "septoria"), ("spider_mites", "spider_mites"),
            ("target_spot", "target_spot"), ("yellow_leaf_curl", "yellow_leaf_curl"), ("mosaic_virus", "mosaic_virus")]
    norm = re.sub(r"[^a-z0-9]+", "_", cond)
    for needle, key in keys:
        if needle in norm:
            return info[key]
    return None


# ------------------------------------------------------------------ TF helpers
def _tf():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        text = str(exc)
        if "DLL load failed" in text or "Application Control" in text:
            raise DependencyMissingError(
                "TensorFlow is installed but Windows blocked its files (Application Control / Smart App Control "
                "policy). Run the app in GitHub Codespaces, WSL or Colab, or ask your administrator to allow it. "
                "Plant disease detection is optional; other modules work without it.") from exc
        raise DependencyMissingError("TensorFlow is not installed. Install with: pip install -r requirements-dl.txt "
                                     "(plant disease detection is optional; other modules work without it).") from exc


def build_model(n_classes: int, size: int = 96, backbone: str = "small_cnn", pretrained: bool = True):
    tf = _tf()
    L = tf.keras.layers
    inputs = tf.keras.Input((size, size, 3))
    x = L.RandomFlip("horizontal_and_vertical")(inputs)
    x = L.RandomRotation(0.15)(x)
    x = L.RandomZoom(0.15)(x)
    x = L.RandomContrast(0.15)(x)
    used_pretrained = False
    if backbone == "mobilenetv2":
        weights = None
        if pretrained:
            try:
                tf.keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights="imagenet", alpha=0.35)
                weights = "imagenet"
            except Exception as exc:  # offline / blocked host
                log.warning("ImageNet weights unavailable (%s); training MobileNetV2 from scratch.", type(exc).__name__)
        base = tf.keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights=weights, alpha=0.35)
        used_pretrained = weights == "imagenet"
        base.trainable = not used_pretrained
        x = L.Rescaling(1 / 127.5, offset=-1)(x)
        x = base(x, training=False if used_pretrained else None)
        x = L.GlobalAveragePooling2D()(x)
    else:
        x = L.Rescaling(1 / 255.0)(x)
        for f in (32, 64, 96, 128):
            x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = L.BatchNormalization(momentum=0.9)(x)
            x = L.ReLU()(x)
            x = L.MaxPooling2D()(x)
        x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    outputs = L.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3 if not used_pretrained else 3e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model, used_pretrained


def _load_array(paths, size: int) -> np.ndarray:
    from concurrent.futures import ThreadPoolExecutor

    def one(p):
        with Image.open(p) as im:
            return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=4) as ex:
        return np.stack(list(ex.map(one, paths)))


def train_disease_model(data_dir: Path, *, leaf_map: Path | None = None, max_per_class: int = 300, size: int = 96,
                        epochs: int = 12, backbone: str = "small_cnn", seed: int = settings.SEED,
                        batch_size: int = 64, out_dir: Path | None = None, save: bool = True) -> dict:
    tf = _tf()
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    t0 = time.time()
    tf.keras.utils.set_random_seed(seed)
    df = discover_images(data_dir)
    n_total = len(df)
    groups, gstats = assign_groups(df, leaf_map)
    df["group"] = groups
    df["split"] = split_dataset(df, groups, seed)
    if max_per_class and max_per_class > 0:
        share = {"train": 0.6, "val": 0.2, "test": 0.2}
        parts = [g.sample(min(len(g), max(1, int(max_per_class * share[sp]))), random_state=seed)
                 for (_, sp), g in df.groupby(["label", "split"])]
        df = pd.concat(parts)
    labels = sorted(df["label"].unique())
    lab2id = {l: i for i, l in enumerate(labels)}
    log.info("Loading %d images (of %d) at %dx%d", len(df), n_total, size, size)
    arr = {s: (_load_array(d["path"], size), d["label"].map(lab2id).to_numpy()) for s, d in df.groupby("split")}
    model, pretrained = build_model(len(labels), size, backbone)
    from sklearn.utils.class_weight import compute_class_weight
    ytr = arr["train"][1]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(labels)), y=ytr)))
    cb = [tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy"),
          tf.keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.5, monitor="val_loss")]
    hist = model.fit(arr["train"][0], ytr, validation_data=arr["val"], epochs=epochs, batch_size=batch_size,
                     class_weight=cw, callbacks=cb, verbose=2)
    proba = model.predict(arr["test"][0], batch_size=128, verbose=0)
    yte, pred = arr["test"][1], proba.argmax(1)
    top3 = float(np.mean([yte[i] in np.argsort(proba[i])[-3:] for i in range(len(yte))]))
    rep = classification_report(yte, pred, labels=list(range(len(labels))), target_names=labels, output_dict=True, zero_division=0)
    metrics = {
        "created_utc": pd.Timestamp.utcnow().isoformat(timespec="seconds"),
        "dataset": "PlantVillage (raw/color)", "backbone": backbone, "imagenet_pretrained": pretrained, "image_size": size,
        "epochs_run": len(hist.history["loss"]), "seed": seed,
        "images_available": n_total, "images_used": int(len(df)), "max_per_class": max_per_class,
        "split_sizes": {s: int(len(a[1])) for s, a in arr.items()}, "grouping": gstats, "classes": labels,
        "test_metrics": {"accuracy": float(accuracy_score(yte, pred)), "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
                         "weighted_f1": float(f1_score(yte, pred, average="weighted", zero_division=0)), "top3_accuracy": top3},
        "per_class": {l: {"precision": rep[l]["precision"], "recall": rep[l]["recall"], "f1": rep[l]["f1-score"], "support": int(rep[l]["support"])} for l in labels},
        "confusion_matrix": {"labels": labels, "matrix": confusion_matrix(yte, pred, labels=list(range(len(labels)))).tolist()},
        "history": {k: [float(x) for x in v] for k, v in hist.history.items() if k in ("loss", "val_loss", "accuracy", "val_accuracy")},
        "train_seconds": round(time.time() - t0, 1),
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__},
        "caveat": "PlantVillage images are lab-style photos on plain backgrounds; accuracy here overstates field performance.",
    }
    if save:
        out = Path(out_dir or settings.DISEASE_MODEL_DIR)
        out.mkdir(parents=True, exist_ok=True)
        model.save(out / "disease_model.keras")
        (out / "labels.json").write_text(json.dumps(labels))
        (out / "metadata.json").write_text(json.dumps({"image_size": size, "backbone": backbone, "imagenet_pretrained": pretrained,
                                                       "created_utc": metrics["created_utc"], "test_metrics": metrics["test_metrics"]}, indent=2))
        settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (settings.RESULTS_DIR / "disease_model_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


# ------------------------------------------------------------------ inference
_cache: dict = {}


def disease_model_available() -> bool:
    d = settings.DISEASE_MODEL_DIR
    return (d / "disease_model.keras").exists() and (d / "labels.json").exists()


def load_disease_model(model_dir: Path | None = None):
    d = Path(model_dir or settings.DISEASE_MODEL_DIR)
    if not (d / "disease_model.keras").exists():
        raise ModelMissingError("No disease model found. Download PlantVillage and run:\n"
                                "  python scripts/download_datasets.py --plantvillage\n  python scripts/train_disease_model.py")
    key = str(d)
    if key not in _cache:
        tf = _tf()
        _cache[key] = (tf.keras.models.load_model(d / "disease_model.keras", compile=False),
                       json.loads((d / "labels.json").read_text()), json.loads((d / "metadata.json").read_text()))
    return _cache[key]


def validate_upload(data: bytes, filename: str, max_mb: float = settings.MAX_UPLOAD_MB) -> Image.Image:
    """Validate an uploaded image (type, size, integrity, dimensions). Returns an RGB PIL image."""
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext not in settings.ALLOWED_IMAGE_TYPES:
        raise ImageValidationError(f"Unsupported file type '.{ext}'. Allowed: {', '.join(settings.ALLOWED_IMAGE_TYPES)}.")
    if len(data) == 0:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise ImageValidationError(f"File is {len(data) / 1048576:.1f} MB; the limit is {max_mb:g} MB.")
    try:
        Image.open(io.BytesIO(data)).verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ImageValidationError(f"The file is not a valid image ({type(exc).__name__}).")
    if img.format not in ("JPEG", "PNG"):
        raise ImageValidationError(f"Image content is {img.format}, not JPEG/PNG.")
    if min(img.size) < 64:
        raise ImageValidationError(f"Image is too small ({img.size[0]}x{img.size[1]}); need at least 64x64 pixels.")
    return img.convert("RGB")


def quality_warnings(img: Image.Image) -> list[str]:
    """Simple OpenCV checks for blur and exposure. Warnings only."""
    import cv2

    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    warnings = []
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 40:
        warnings.append("The image looks blurry; results may be unreliable.")
    m = float(gray.mean())
    if m < 40:
        warnings.append("The image is very dark.")
    elif m > 220:
        warnings.append("The image is overexposed.")
    return warnings


def preprocess_image(img: Image.Image, size: int) -> np.ndarray:
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype="float32")[None]


def predict_image(img: Image.Image, k: int = 3, model_dir: Path | None = None) -> dict:
    model, labels, meta = load_disease_model(model_dir)
    proba = model.predict(preprocess_image(img, meta["image_size"]), verbose=0)[0]
    order = np.argsort(proba)[::-1][:k]
    top = [{"label": labels[i], "probability": float(proba[i]), "plant": parse_label(labels[i])[0], "condition": parse_label(labels[i])[1]} for i in order]
    return {"top": top, "info": disease_info_for(top[0]["label"]), "low_confidence": top[0]["probability"] < 0.6,
            "model_meta": meta}
