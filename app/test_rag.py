"""Offline checks for chunking, citation verification, and document deletion.

Run: PYTHONPATH=app pytest app/
"""
import pytest

from rag import (
    BilingualTokenizer,
    _norm,
    _vid,
    answer,
    chunk_text,
    delete_document,
    ingest,
    n_tokens,
    reset_clients,
    retrieve,
    using_memory_backend,
    verify_citations,
)


def test_chunking():
    text = "\n\n".join(f"Paragraph {i}. " + "Some filler sentence here. " * 20 for i in range(30))
    chunks = chunk_text(text, max_tokens=200, overlap=40)
    assert len(chunks) > 1
    assert all(n_tokens(c) <= 200 for c in chunks)
    # every paragraph survives somewhere
    assert all(any(f"Paragraph {i}." in c for c in chunks) for i in range(30))
    # one giant sentence gets hard-split, still under limit
    assert all(n_tokens(c) <= 50 for c in chunk_text("word " * 500, max_tokens=50, overlap=10))
    assert chunk_text("") == []


def test_thai_chunking():
    # no periods, space-separated Thai sentences, one long paragraph
    th = " ".join(["บริษัทมีนโยบายการคืนสินค้าภายในสามสิบวันนับจากวันที่ได้รับสินค้า"] * 60)
    chunks = chunk_text(th, max_tokens=120, overlap=20)
    assert len(chunks) > 1 and all(n_tokens(c) <= 120 for c in chunks)
    assert all("\ufffd" not in c for c in chunks)  # never split a Thai char's bytes
    # one unbroken Thai run (no spaces) still splits on word boundaries
    run = chunk_text("การคืนสินค้า" * 200, max_tokens=80, overlap=0)
    assert len(run) > 1 and all("\ufffd" not in c and n_tokens(c) <= 80 for c in run)


def test_bilingual_tokenizer():
    tok = BilingualTokenizer()("นโยบายการคืนสินค้าภายใน 30 วัน Refund policies")
    assert "สินค้า" in tok and "นโยบาย" in tok  # Thai segmented into words
    assert "refund" in tok and "polici" in tok  # English lowercased + stemmed
    assert "ภายใน" not in tok  # Thai stopword removed


def test_ids_ascii():
    assert _vid("คู่มือ#1.md").isascii() and "#" not in _vid("a#b")
    assert _vid("a") != _vid("ab") and len(_vid("ก" * 200)) <= 480


def test_citations():
    texts = ["Pinecone supports sparse-dense vectors with the dotproduct metric.", "GPT-4o was released in 2024."]
    ok = verify_citations("Use dotproduct [1]. Released 2024 [2].", [
        {"source_id": 1, "quote": "supports sparse-dense vectors with the dotproduct metric"},
        {"source_id": 2, "quote": "GPT-4o was released in 2024"},
    ], texts)
    assert ok["verified"] and ok["unsupported_markers"] == []

    fake = verify_citations("Released 2023 [2].", [{"source_id": 2, "quote": "released in 2023"}], texts)
    assert not fake["verified"] and fake["unsupported_markers"] == [2]

    missing = verify_citations("Claim [1][3].", [{"source_id": 1, "quote": "dotproduct metric"}], texts)
    assert not missing["verified"] and missing["unsupported_markers"] == [3]

    out_of_range = verify_citations("X [9].", [{"source_id": 9, "quote": "anything"}], texts)
    assert not out_of_range["verified"]

    empty_quote = verify_citations("X [1].", [{"source_id": 1, "quote": "  "}], texts)
    assert not empty_quote["verified"]
    trivial = verify_citations("X [1].", [{"source_id": 1, "quote": "the"}], texts)
    assert not trivial["verified"]


def test_thai_citations():
    assert _norm("ที่ทีม") == "ที่ทีม"  # vowel/tone marks kept
    texts = ["บริษัทมีนโยบายการคืนสินค้าภายใน 30 วัน นับจากวันที่ได้รับสินค้า"]
    ok = verify_citations("คืนสินค้าได้ภายใน 30 วัน [1]", [{"source_id": 1, "quote": "การคืนสินค้า ภายใน 30 วัน"}], texts)
    assert ok["verified"]  # spacing differences tolerated
    bad = verify_citations("คืนสินค้าได้ภายใน 60 วัน [1]", [{"source_id": 1, "quote": "การคืนสินค้าภายใน 60 วัน"}], texts)
    assert not bad["verified"]
    # Thai question answered from English source: quote stays in source language
    mixed = verify_citations("ใช้ dotproduct [1]", [{"source_id": 1, "quote": "dotproduct metric"}],
                             ["Use the dotproduct metric."])
    assert mixed["verified"]


class _Vec:
    def __init__(self, id):
        self.id = id


class StubIndex:
    """Pinecone stand-in: list pages are iterable items with .id, like ListResponse."""

    def __init__(self, ids):
        self.ids = list(ids)

    def list(self, *, prefix=None, **_k):
        matched = [i for i in self.ids if prefix is None or i.startswith(prefix)]
        for i in matched:  # one id per page, so delete must walk every page
            yield [_Vec(i)]

    def delete(self, *, ids, **_k):
        drop = set(ids)
        self.ids = [i for i in self.ids if i not in drop]


def test_delete_document_removes_only_that_document(monkeypatch):
    thai, other = "คู่มือ.md", "other.md"
    stub = StubIndex([
        f"{_vid('notes')}#0",
        f"{_vid('notes')}#1",
        f"{_vid('notes-extra')}#0",  # shares a string prefix with "notes"; must survive
        f"{_vid(thai)}#0",
        f"{_vid(thai)}#1",
        f"{_vid(other)}#0",
    ])
    monkeypatch.setattr("rag.index", lambda: stub)

    assert delete_document("notes") == 2
    assert f"{_vid('notes-extra')}#0" in stub.ids
    assert not any(i.startswith(f"{_vid('notes')}#") for i in stub.ids)

    assert delete_document(thai) == 2
    assert stub.ids == [f"{_vid('notes-extra')}#0", f"{_vid(other)}#0"]

    assert delete_document("missing") == 0
    assert stub.ids == [f"{_vid('notes-extra')}#0", f"{_vid(other)}#0"]


@pytest.fixture
def memory_backend(monkeypatch):
    monkeypatch.setenv("RAG_BACKEND", "memory")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    reset_clients()
    yield
    reset_clients()


def test_default_backend_unset(monkeypatch):
    monkeypatch.delenv("RAG_BACKEND", raising=False)
    assert using_memory_backend() is False


def test_memory_backend_ingest_retrieve_answer_and_delete(memory_backend):
    docs = {
        "refund.md": "Customers may request a refund within 30 days of receiving the product.",
        "hours.md": "The support desk is open on weekdays from 9am to 5pm.",
        "shipping.md": "Standard shipping takes five business days inside the country.",
    }
    for doc_id, text in docs.items():
        assert ingest(doc_id, text, doc_id) >= 1

    hits = retrieve("How many days do I have to request a refund?", top_k=2)
    assert hits
    assert any("refund within 30 days" in h["text"] for h in hits)

    result = answer("How many days do I have to request a refund?")
    assert result["sources"]
    assert result["citations"]
    assert result["citations"][0]["source_id"] == 1
    quote = result["citations"][0]["quote"]
    assert quote in result["sources"][0]["text"]
    checked = verify_citations(result["answer"], [
        {"source_id": c["source_id"], "quote": c["quote"]} for c in result["citations"]
    ], [s["text"] for s in result["sources"]])
    assert checked["verified"] is True
    assert result["verified"] is True
    assert result["unsupported_markers"] == []

    assert delete_document("refund.md") >= 1
    leftover = retrieve("How many days do I have to request a refund?", top_k=5)
    assert all(h["doc_id"] != "refund.md" for h in leftover)
    assert delete_document("refund.md") == 0
    assert delete_document("hours.md") >= 1
    assert delete_document("shipping.md") >= 1


def test_memory_backend_thai_answer_citations(memory_backend):
    ingest("คู่มือ.md", "บริษัทมีนโยบายการคืนสินค้าภายใน 30 วัน นับจากวันที่ได้รับสินค้า", "คู่มือ.md")
    result = answer("คืนสินค้าได้กี่วัน?")
    assert result["verified"] is True
    assert result["citations"][0]["quote"] in result["sources"][0]["text"]
    assert delete_document("คู่มือ.md") >= 1


if __name__ == "__main__":
    test_chunking()
    test_thai_chunking()
    test_bilingual_tokenizer()
    test_ids_ascii()
    test_citations()
    test_thai_citations()
    print("ok")
