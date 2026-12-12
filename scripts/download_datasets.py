#!/usr/bin/env python
"""Download datasets. Usage:
    python scripts/download_datasets.py                 # district crop dataset (+ docs)
    python scripts/download_datasets.py --plantvillage  # plant disease images (~1-2 GB, git sparse checkout)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings  # noqa: E402
from src.data_loader import download_district_dataset, load_district_dataset  # noqa: E402

PLANTVILLAGE_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"


def download_plantvillage(dest: Path) -> Path:
    if dest.exists() and (dest / ".git").exists():
        print(f"Repository already at {dest}")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", PLANTVILLAGE_REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "raw/color"], check=True)
    return dest / "raw" / "color"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plantvillage", action="store_true", help="also fetch PlantVillage colour images")
    args = ap.parse_args()
    path = download_district_dataset(force=args.force)
    df = load_district_dataset(path)
    print(f"OK: {path}  rows={len(df):,} cols={df.shape[1]} districts={df['district_key'].nunique()} "
          f"states={df['state'].nunique()} classes={df['dominant_crop'].nunique()}")
    if args.plantvillage:
        out = download_plantvillage(settings.EXTERNAL_DIR / "PlantVillage-Dataset")
        print(f"PlantVillage colour images at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
