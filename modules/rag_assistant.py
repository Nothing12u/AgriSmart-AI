"""AI Agricultural Assistant: source-grounded RAG with citations."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config import settings
from src import rag_engine as rag
from src.ui import disclaimer, page_title
from src.utils import safe_filename

MAX_DOC_MB = 10


@st.cache_resource(show_spinner="Loading document index…")
def _store(_stamp: float):
    return rag.load_store()


def _stamp() -> float:
    p = settings.RAG_INDEX_DIR / "manifest.json"
    return p.stat().st_mtime if p.exists() else 0.0


def render() -> None:
    page_title("AI Agricultural Assistant", "Answers come only from indexed documents, with numbered citations.")
    disclaimer("rag")
    st_llm = rag.llm_status()
    (st.success if st_llm["configured"] else st.info)(st_llm["message"], icon="🤖" if st_llm["configured"] else "ℹ️")

    with st.expander("Documents and index", expanded=not rag.index_exists()):
        st.markdown(f"Starter notes are in `knowledge_base/` (project-authored, sourced from the dataset card and TNAU chart). "
                    f"Add trusted PDFs/text (ICAR, state agricultural universities, official extension documents) below. "
                    f"Check each source's licence; files you upload are **stored on this machine** in `data/external/documents/`.")
        ups = st.file_uploader("Add documents (PDF, TXT, MD)", type=["pdf", "txt", "md"], accept_multiple_files=True)
        c = st.columns(3)
        title, pub, url = c[0].text_input("Title (optional)"), c[1].text_input("Publisher (optional)"), c[2].text_input("Source URL / licence (optional)")
        if ups and st.button("Save uploaded documents"):
            settings.ensure_dirs()
            meta_p = settings.USER_DOCS_DIR / "sources.json"
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            for u in ups:
                if u.size > MAX_DOC_MB * 1048576:
                    st.error(f"{u.name} exceeds {MAX_DOC_MB} MB; skipped.")
                    continue
                name = safe_filename(u.name)
                (settings.USER_DOCS_DIR / name).write_bytes(u.getvalue())
                meta[name] = {"title": title or name, "publisher": pub or None, "url": url or None, "license": None}
            meta_p.write_text(json.dumps(meta, indent=2))
            st.success("Saved. Rebuild the index to include them.")
        if st.button("Build / rebuild index", type="primary"):
            try:
                with st.spinner("Indexing…"):
                    info = rag.build_index()
                st.success(f"Indexed {info['documents']} documents / {info['chunks']} chunks ({info['embedding']} + {info['vector_backend']}).")
            except rag.RagError as e:
                st.error(str(e), icon="🚫")
        if rag.index_exists():
            man = json.loads((settings.RAG_INDEX_DIR / "manifest.json").read_text())["manifest"]
            st.dataframe(pd.DataFrame(man)[["file", "title", "publisher", "license", "chunks", "provenance_documented"]], hide_index=True)
    if not rag.index_exists():
        st.warning("Build the index to start asking questions.", icon="📚")
        return
    store = _store(_stamp())
    c = st.columns([4, 1, 1])
    q = c[0].text_input("Ask a question", placeholder="e.g. Which months does the Rabi season cover?")
    k = c[1].number_input("Passages", 1, 10, 4)
    ms = c[2].number_input("Min score", 0.0, 1.0, 0.04, 0.01)
    if q:
        try:
            with st.spinner("Searching…"):
                r = rag.answer_question(q, store, k=int(k), min_score=float(ms))
        except (ValueError, rag.RagError) as e:
            st.error(str(e), icon="🚫")
            return
        if not r["supported"]:
            st.warning(r["answer"], icon="🔍")
        else:
            st.markdown(r["answer"])
            if r.get("warning"):
                st.warning(r["warning"])
            st.caption(f"Mode: {r['mode']}")
        if r["citations"]:
            st.subheader("Sources")
            for cit, p in zip(r["citations"], r["passages"]):
                with st.expander(f"[{cit['n']}] {cit['title']} — {cit['source']}" + (f", p.{cit['page']}" if cit["page"] else "") + f" (score {cit['score']})"):
                    st.write(p["text"])
                    st.caption(f"URL: {cit['url'] or 'n/a'} · Licence: {cit['license'] or 'not recorded'}")
