import json

import pytest

from src import rag_engine as rag


@pytest.fixture()
def store(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "rice.txt").write_text("Rice transplanting is done in the kharif season. Standing water of five centimetres helps weed control in paddy fields. " * 8)
    (docs / "wheat.md").write_text("Wheat is sown in the rabi season after the monsoon recedes. Timely sowing in November improves wheat yield. " * 8)
    (docs / "sources.json").write_text(json.dumps({"rice.txt": {"title": "Rice notes", "publisher": "Test", "url": "http://x", "license": "CC0"}}))
    idx = tmp_path / "idx"
    info = rag.build_index([docs], idx, backend="tfidf")
    assert info["documents"] == 2 and info["chunks"] >= 2
    return rag.load_store(idx)


def test_retrieval_ranks_relevant_document(store):
    r = store.retrieve("When is wheat sown?", k=2)
    assert r and r[0]["source"] == "wheat.md"
    r = store.retrieve("paddy weed control standing water", k=2)
    assert r[0]["source"] == "rice.txt" and r[0]["license"] == "CC0"


def test_unanswerable_question_is_refused(store):
    res = rag.answer_question("What is the capital of France?", store, use_llm=False)
    assert res["mode"] == "refusal" and not res["supported"] and res["answer"] == rag.REFUSAL and not res["citations"]


def test_extractive_answer_has_citations(store):
    res = rag.answer_question("When is wheat sown?", store, use_llm=False)
    assert res["mode"] == "extractive" and res["citations"][0]["source"] == "wheat.md" and "[1]" in res["answer"]


def test_llm_path_with_mocked_provider(store, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible"); monkeypatch.setenv("LLM_API_KEY", "k"); monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setattr(rag, "call_llm", lambda s, u, timeout=60: "Wheat is sown in the rabi season [1].")
    res = rag.answer_question("When is wheat sown?", store)
    assert res["mode"] == "llm" and res["cited_numbers"] == [1]
    monkeypatch.setattr(rag, "call_llm", lambda s, u, timeout=60: "Probably October.")
    assert rag.answer_question("When is wheat sown?", store)["warning"]
    monkeypatch.setattr(rag, "call_llm", lambda s, u, timeout=60: rag.REFUSAL)
    assert rag.answer_question("When is wheat sown?", store)["mode"] == "refusal"


def test_app_starts_without_llm_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic"); monkeypatch.delenv("LLM_API_KEY", raising=False)
    st = rag.llm_status()
    assert not st["configured"] and "LLM_API_KEY" in st["message"]
    monkeypatch.setenv("LLM_PROVIDER", "none")
    assert not rag.llm_status()["configured"]


def test_no_index_and_empty_inputs(tmp_path):
    with pytest.raises(rag.RagError) as e:
        rag.load_store(tmp_path / "none")
    assert e.value.kind == "no_index"
    with pytest.raises(rag.RagError):
        rag.build_index([tmp_path], tmp_path / "i")
    with pytest.raises(ValueError):
        rag.answer_question("  ", None)


def test_pdf_ingestion(tmp_path):
    from pypdf import PdfWriter
    w = PdfWriter(); w.add_blank_page(200, 200)
    p = tmp_path / "blank.pdf"; w.write(p)
    chunks, man = rag.ingest_folders([tmp_path])
    assert man[0]["file"] == "blank.pdf" and man[0]["chunks"] == 0 and chunks == []
