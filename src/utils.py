"""Shared helpers: logging, safe paths, hashing, standard disclaimers."""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path


def get_logger(name: str) -> logging.Logger:
    root = logging.getLogger("agrismart")
    if not root.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(h)
        root.setLevel(logging.INFO)
        root.propagate = False
    return root.getChild(name)


def safe_join(base: Path, *parts: str) -> Path:
    """Join paths and refuse anything that escapes ``base`` (path traversal)."""
    base = Path(base).resolve()
    target = base.joinpath(*parts).resolve()
    if base != target and base not in target.parents:
        raise ValueError(f"Unsafe path outside {base}: {target}")
    return target


def safe_filename(name: str) -> str:
    name = Path(name).name
    return re.sub(r"[^A-Za-z0-9._ -]", "_", name)[:120] or "file"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"


DISCLAIMERS = {
    "crop": (
        "Model estimate, not an agronomic recommendation. The target is the crop with the "
        "largest sown area in a district-year-season; it is not proven to be the optimal, "
        "most profitable or highest-yielding crop. Inputs are district-level, not farm-plot measurements."
    ),
    "soil": (
        "District-level soil values are means of 1 km SoilGrids pixels. They are not farm-plot "
        "measurements, and SoilGrids total nitrogen is not equivalent to available nitrogen on a "
        "Soil Health Card. Test your own soil."
    ),
    "fertilizer": (
        "Guidance only. Validate with a soil test and your local agricultural extension service "
        "before applying any fertilizer. No application rates are generated here."
    ),
    "weather": "Live forecast data from the configured weather provider; not the historical climate used to train the crop model.",
    "disease": (
        "Preliminary image-based prediction. It cannot diagnose every plant disease and must be "
        "verified by an agricultural expert."
    ),
    "market": "Prices are reported market records, not forecasts. Always check the date of the latest record.",
    "rag": "Answers are generated only from the indexed documents. Verify important decisions with an agricultural expert.",
}
