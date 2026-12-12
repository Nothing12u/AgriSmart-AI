#!/usr/bin/env python
"""Validate and clean the district dataset; write data/processed/ outputs and a data-quality report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings  # noqa: E402
from src.data_loader import data_quality_report, load_district_dataset, validate_district_dataset  # noqa: E402
from src.preprocessing import clean_dataset, filter_rare_classes  # noqa: E402

if __name__ == "__main__":
    settings.ensure_dirs()
    raw = load_district_dataset()
    rep = validate_district_dataset(raw)
    clean = clean_dataset(raw)
    model_df, info = filter_rare_classes(clean, settings.MIN_CLASS_ROWS)
    clean.to_csv(settings.PROCESSED_DIR / "district_clean.csv", index=False)
    model_df.to_csv(settings.PROCESSED_DIR / "district_modelling.csv", index=False)
    out = {"validation": {"ok": rep.ok, "warnings": rep.warnings, "stats": rep.stats}, "quality": data_quality_report(raw), "class_filter": info}
    (settings.RESULTS_DIR / "data_quality_report.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"clean rows={len(clean):,}; modelling rows={len(model_df):,} ({info['classes_kept']} classes kept, {info['classes_dropped']} dropped)")
