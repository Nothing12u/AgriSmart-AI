#!/usr/bin/env python
"""Build the FAISS document index from knowledge_base/ (starter notes) and data/external/documents/ (your PDFs)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings  # noqa: E402
from src.rag_engine import build_index  # noqa: E402

if __name__ == "__main__":
    settings.ensure_dirs()
    info = build_index()
    print(f"Indexed {info['documents']} documents / {info['chunks']} chunks with {info['embedding']} + {info['vector_backend']}")
    for d in info["manifest"]:
        print(f" - {d['file']}: {d['chunks']} chunks, provenance documented: {d['provenance_documented']}")
