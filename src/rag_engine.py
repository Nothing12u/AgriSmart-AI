"""Lightweight, source-grounded RAG over local PDF/text documents.

Pipeline: ingest (txt/md/pdf) -> chunk (word windows with overlap, page-aware) -> embed -> FAISS
(inner product on L2-normalised vectors) -> retrieve -> answer with an LLM (configurable) or an
extractive fallback -> citations. Answers are produced only from retrieved passages; if retrieval
confidence is below a threshold the assistant says it cannot answer from the documents.

Embeddings: default ``tfidf`` (offline, no model download, good for keyword-rich domain documents).
Optional ``sbert`` (sentence-transformers) via EMBEDDING_BACKEND=sbert for semantic matching.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import requests

from config import settings
from src.utils import get_logger, sha256_file

log = get_logger("rag")

REFUSAL = "The indexed documents do not contain enough information to answer this question."
SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    id: int
    source: str
    title: str
    page: int | None
    text: str
    url: str | None = None
    license: str | None = None
    publisher: str | None = None


class RagError(Exception):
    """kind: 'no_index' | 'config' | 'llm' | 'ingest'."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


# ----------------------------------------------------------------- ingestion
def _read_pdf(path: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    except Exception as exc:
        raise RagError("ingest", f"Could not read PDF {path.name}: {exc}")


def _read_text(path: Path) -> list[tuple[int | None, str]]:
    return [(None, path.read_text(encoding="utf-8", errors="replace"))]


def load_provenance(folder: Path) -> dict:
    """``sources.json`` in a folder maps file name -> {title, publisher, url, license}."""
    p = folder / "sources.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            log.warning("Invalid JSON in %s", p)
    return {}


def chunk_words(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


def ingest_folders(folders: list[Path], size: int = 180, overlap: int = 40) -> tuple[list[Chunk], list[dict]]:
    chunks: list[Chunk] = []
    manifest: list[dict] = []
    for folder in folders:
        folder = Path(folder)
        if not folder.exists():
            continue
        prov = load_provenance(folder)
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
                continue
            pages = _read_pdf(path) if path.suffix.lower() == ".pdf" else _read_text(path)
            meta = prov.get(path.name, {})
            n0 = len(chunks)
            for page, text in pages:
                text = re.sub(r"\s+", " ", text).strip()
                for piece in chunk_words(text, size, overlap):
                    chunks.append(Chunk(len(chunks), path.name, meta.get("title", path.stem), page, piece,
                                        meta.get("url"), meta.get("license"), meta.get("publisher")))
            manifest.append({"file": path.name, "sha256": sha256_file(path), "chunks": len(chunks) - n0,
                             "title": meta.get("title", path.stem), "publisher": meta.get("publisher"),
                             "url": meta.get("url"), "license": meta.get("license"),
                             "provenance_documented": bool(meta)})
    return chunks, manifest


# ----------------------------------------------------------------- embeddings
_QUESTION_WORDS = {"does", "do", "did", "mean", "means", "meant", "cover", "covers", "covered", "tell", "explain", "give",
                   "please", "can", "could", "would", "should", "must", "use", "used", "using", "about", "get", "make"}


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, max_features: int = 4096):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

        self.vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True, ngram_range=(1, 2),
                                   stop_words=sorted(set(ENGLISH_STOP_WORDS) | _QUESTION_WORDS), min_df=1)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self.vec.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        m = self.vec.transform(texts).toarray().astype("float32")
        return _l2(m)


class SbertEmbedder:
    name = "sbert"

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RagError("config", "EMBEDDING_BACKEND=sbert requires `pip install sentence-transformers`.") from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts):
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(self.model.encode(texts, show_progress_bar=False), dtype="float32"))

    def __getstate__(self):  # persist only the model name
        return {"model_name": self.model_name}

    def __setstate__(self, s):
        self.__init__(s["model_name"])


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype("float32")


def make_embedder(backend: str | None = None):
    backend = backend or settings.EMBEDDING_BACKEND()
    if backend == "sbert":
        return SbertEmbedder(settings.EMBEDDING_MODEL())
    if backend == "tfidf":
        return TfidfEmbedder()
    raise RagError("config", f"Unknown EMBEDDING_BACKEND '{backend}' (use 'tfidf' or 'sbert').")


# ----------------------------------------------------------------- index
class VectorIndex:
    """FAISS inner-product index with a NumPy fallback if faiss is not installed."""

    def __init__(self, vectors: np.ndarray):
        self.dim = vectors.shape[1]
        try:
            import faiss

            self._faiss = faiss
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(vectors)
            self.backend = "faiss"
        except ImportError:  # pragma: no cover
            self._faiss, self.index, self.backend = None, vectors, "numpy"

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, len(self))
        if self.backend == "faiss":
            s, i = self.index.search(q, k)
            return s[0], i[0]
        s = (self.index @ q[0])
        i = np.argsort(-s)[:k]
        return s[i], i

    def __len__(self):
        return self.index.ntotal if self.backend == "faiss" else len(self.index)

    def save(self, folder: Path):
        if self.backend == "faiss":
            self._faiss.write_index(self.index, str(folder / "index.faiss"))
        else:  # pragma: no cover
            np.save(folder / "vectors.npy", self.index)

    @classmethod
    def load(cls, folder: Path) -> "VectorIndex":
        try:
            import faiss

            obj = cls.__new__(cls)
            obj._faiss, obj.backend = faiss, "faiss"
            obj.index = faiss.read_index(str(folder / "index.faiss"))
            obj.dim = obj.index.d
            return obj
        except ImportError:  # pragma: no cover
            return cls(np.load(folder / "vectors.npy"))


class RagStore:
    def __init__(self, chunks: list[Chunk], embedder, index: VectorIndex, manifest: list[dict]):
        self.chunks, self.embedder, self.index, self.manifest = chunks, embedder, index, manifest

    def retrieve(self, query: str, k: int = 5, min_score: float = 0.04) -> list[dict]:
        q = self.embedder.encode([query])
        scores, ids = self.index.search(q, k)
        out = []
        for s, i in zip(scores, ids):
            if i < 0 or s < min_score:
                continue
            c = self.chunks[int(i)]
            out.append({**asdict(c), "score": float(s)})
        return out


def build_index(folders: list[Path] | None = None, out_dir: Path | None = None, backend: str | None = None) -> dict:
    folders = folders or [settings.STARTER_KB_DIR, settings.USER_DOCS_DIR]
    out_dir = Path(out_dir or settings.RAG_INDEX_DIR)
    chunks, manifest = ingest_folders(folders)
    if not chunks:
        raise RagError("ingest", "No readable documents (.pdf, .txt, .md) were found to index.")
    emb = make_embedder(backend)
    emb.fit([c.text for c in chunks])
    vectors = emb.encode([c.text for c in chunks])
    idx = VectorIndex(vectors)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx.save(out_dir)
    joblib.dump(emb, out_dir / "embedder.joblib")
    (out_dir / "chunks.jsonl").write_text("\n".join(json.dumps(asdict(c)) for c in chunks), encoding="utf-8")
    info = {"documents": len(manifest), "chunks": len(chunks), "embedding": emb.name, "vector_backend": idx.backend,
            "manifest": manifest}
    (out_dir / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def index_exists(out_dir: Path | None = None) -> bool:
    d = Path(out_dir or settings.RAG_INDEX_DIR)
    return (d / "chunks.jsonl").exists() and (d / "embedder.joblib").exists()


def load_store(out_dir: Path | None = None) -> RagStore:
    d = Path(out_dir or settings.RAG_INDEX_DIR)
    if not index_exists(d):
        raise RagError("no_index", "No document index yet. Build it from the AI Agricultural Assistant page "
                                   "or run `python scripts/build_rag_index.py`.")
    chunks = [Chunk(**json.loads(line)) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["manifest"]
    return RagStore(chunks, joblib.load(d / "embedder.joblib"), VectorIndex.load(d), manifest)


# ----------------------------------------------------------------- LLM
def llm_status() -> dict:
    prov = settings.LLM_PROVIDER()
    if prov == "none":
        return {"configured": False, "provider": "none", "message": "No LLM configured (LLM_PROVIDER=none): the assistant shows extractive, cited passages instead of a written answer."}
    if not settings.LLM_API_KEY():
        return {"configured": False, "provider": prov, "message": f"LLM_PROVIDER={prov} but LLM_API_KEY is not set. Add it to .env (see .env.example)."}
    if not settings.LLM_MODEL():
        return {"configured": False, "provider": prov, "message": "LLM_MODEL is not set. Set it to a model name offered by your provider."}
    if prov not in ("anthropic", "openai", "openai_compatible"):
        return {"configured": False, "provider": prov, "message": f"Unknown LLM_PROVIDER '{prov}' (use anthropic, openai, openai_compatible or none)."}
    return {"configured": True, "provider": prov, "message": f"LLM: {prov} / {settings.LLM_MODEL()}"}


SYSTEM_PROMPT = (
    "You are an agricultural information assistant. Answer the question using ONLY the numbered context "
    "passages provided. Cite the passages you use as [1], [2], etc. after each claim. If the passages do not "
    f"contain the answer, reply exactly: \"{REFUSAL}\" Do not add facts from outside the passages, do not give "
    "numeric fertilizer or pesticide doses unless a passage states them, and keep the answer concise."
)


def build_prompt(question: str, passages: list[dict]) -> str:
    ctx = "\n\n".join(f"[{i}] ({p['title']}, p.{p['page'] or '-'})\n{p['text']}" for i, p in enumerate(passages, 1))
    return f"Context passages:\n\n{ctx}\n\nQuestion: {question}"


def call_llm(system: str, user: str, timeout: float = 60) -> str:
    st = llm_status()
    if not st["configured"]:
        raise RagError("config", st["message"])
    prov, key, model = st["provider"], settings.LLM_API_KEY(), settings.LLM_MODEL()
    try:
        if prov == "anthropic":
            base = (settings.LLM_BASE_URL() or "https://api.anthropic.com").rstrip("/")
            r = requests.post(f"{base}/v1/messages", timeout=timeout,
                              headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                              json={"model": model, "max_tokens": 800, "system": system, "temperature": 0,
                                    "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text").strip()
        base = (settings.LLM_BASE_URL() or "https://api.openai.com/v1").rstrip("/")
        r = requests.post(f"{base}/chat/completions", timeout=timeout,
                          headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
                          json={"model": model, "temperature": 0,
                                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except requests.HTTPError as exc:
        raise RagError("llm", f"LLM provider returned HTTP {exc.response.status_code}. Check key, model name and quota.")
    except (requests.ConnectionError, requests.Timeout):
        raise RagError("llm", "Could not reach the LLM provider (network/timeout).")
    except (KeyError, ValueError, IndexError):
        raise RagError("llm", "Unexpected response format from the LLM provider.")


def _best_sentences(question: str, text: str, n: int = 2) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text)
    q = set(re.findall(r"[a-z]{3,}", question.lower()))
    scored = sorted(sents, key=lambda s: -len(q & set(re.findall(r"[a-z]{3,}", s.lower()))))
    return " ".join(scored[:n])


def answer_question(question: str, store: RagStore, k: int = 4, min_score: float = 0.04, use_llm: bool = True) -> dict:
    question = (question or "").strip()
    if len(question) < 3:
        raise ValueError("Please enter a question.")
    passages = store.retrieve(question, k=k, min_score=min_score)
    if not passages:
        return {"answer": REFUSAL, "mode": "refusal", "supported": False, "citations": [], "passages": []}
    citations = [{"n": i, "title": p["title"], "source": p["source"], "page": p["page"], "url": p["url"],
                  "license": p["license"], "score": round(p["score"], 3)} for i, p in enumerate(passages, 1)]
    if use_llm and llm_status()["configured"]:
        text = call_llm(SYSTEM_PROMPT, build_prompt(question, passages))
        if text.strip().strip('"') == REFUSAL:
            return {"answer": REFUSAL, "mode": "refusal", "supported": False, "citations": citations, "passages": passages}
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        valid = cited & set(range(1, len(passages) + 1))
        warn = None if valid else "The model did not cite any passage; treat this answer with caution and check the sources below."
        return {"answer": text, "mode": "llm", "supported": True, "citations": citations, "passages": passages,
                "cited_numbers": sorted(valid), "warning": warn}
    lines = [f"[{i}] {_best_sentences(question, p['text'])}" for i, p in enumerate(passages, 1)]
    return {"answer": "Relevant passages from the indexed documents (no LLM configured, so no written summary):\n\n" + "\n\n".join(lines),
            "mode": "extractive", "supported": True, "citations": citations, "passages": passages}
