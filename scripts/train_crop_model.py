#!/usr/bin/env python
"""Train and evaluate the district-level crop model; saves artifacts and metrics.

    python scripts/train_crop_model.py             # full comparison (RF, ExtraTrees, HGB) + stress test
    python scripts/train_crop_model.py --quick     # Random Forest only, 3-fold CV, no stress test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings  # noqa: E402
from src.crop_model import train_crop_model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", nargs="*", help="subset of: random_forest extra_trees hist_gradient_boosting")
    ap.add_argument("--min-class-rows", type=int, default=settings.MIN_CLASS_ROWS)
    ap.add_argument("--no-stress", action="store_true")
    ap.add_argument("--dataset", type=Path, default=None)
    args = ap.parse_args()
    kwargs = dict(min_class_rows=args.min_class_rows, dataset_path=args.dataset, stress_test=not args.no_stress)
    if args.quick:
        kwargs.update(models=["random_forest"], cv_splits=3, stress_test=False)
    elif args.models:
        kwargs.update(models=["majority_baseline", *args.models])
    m = train_crop_model(**kwargs)
    t = m["test_metrics"]
    print(f"best={m['best_model']} accuracy={t['accuracy']:.4f} macro_f1={t['macro_f1']:.4f} "
          f"weighted_f1={t['weighted_f1']:.4f} top3={t['top3_accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
