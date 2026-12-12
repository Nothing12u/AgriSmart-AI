#!/usr/bin/env python
"""Train the plant disease classifier on PlantVillage colour images.

    python scripts/download_datasets.py --plantvillage
    python scripts/train_disease_model.py                       # quick CPU run (<=300 images/class, 96px)
    python scripts/train_disease_model.py --max-per-class 0 --backbone mobilenetv2 --size 128 --epochs 15   # full data
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings  # noqa: E402
from src.disease_model import train_disease_model  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=settings.EXTERNAL_DIR / "PlantVillage-Dataset" / "raw" / "color")
    ap.add_argument("--leaf-map", type=Path, default=settings.EXTERNAL_DIR / "PlantVillage-Dataset" / "leaf-map.json")
    ap.add_argument("--max-per-class", type=int, default=300, help="0 = use all images")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--backbone", choices=["small_cnn", "mobilenetv2"], default="small_cnn")
    a = ap.parse_args()
    m = train_disease_model(a.data_dir, leaf_map=a.leaf_map, max_per_class=a.max_per_class, size=a.size,
                            epochs=a.epochs, backbone=a.backbone)
    t = m["test_metrics"]
    print(f"test accuracy={t['accuracy']:.4f} macro_f1={t['macro_f1']:.4f} top3={t['top3_accuracy']:.4f} "
          f"(pretrained={m['imagenet_pretrained']}, images used={m['images_used']})")
