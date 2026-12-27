"""Offline /query citation tests: page, chapter, quote, and score from stored metadata."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
import rag
from memory_backend import _pick_quote, _source_one

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "moby_dick" / "pg2701_excerpt.txt"
SCRIPT = ROOT / "scripts" / "build_moby_dick.py"

_SPEC = importlib.util.spec_from_file_location("build_moby_dick", SCRIPT)
assert _SPEC and _SPEC.loader
build_moby_dick = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_moby_dick)

CITATION_FIELDS = ("document", "page_start", "page_end", "chapter", "quote", "score", "verified")
SOURCE_FIELDS = ("n", "id", "source", "score", "text", "page_start", "page_end", "chapter")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _build_fixture(tmp_path: Path) -> tuple[Path, dict]:
    pdf_path = tmp_path / "moby.pdf"
    map_path = tmp_path / "moby.json"
    page_map = build_moby_dick.build(FIXTURE.read_text(encoding="utf-8"), pdf_path, map_path)
    return pdf_path, page_map


class _Msg:
    def __init__(self, content: str):
        self.content = content


class _Choice:
    def __init__(self, content: str):
        self.message = _Msg(content)


class _ChatResponse:
    def __init__(self, content: str):
        self.choices = [_Choice(content)]


def _install_llm(monkeypatch, extra_citation: dict | None = None) -> dict:
    """Return a real quote from source [1]; optionally attach invented citation fields."""
    captured: dict = {}

    def create(*, model, messages, **_k):
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        captured["user"] = user
        quote = _pick_quote(_source_one(user))
        citation = {"source_id": 1, "quote": quote}
        if extra_citation:
            citation.update(extra_citation)
        payload = {
            "answer": f"{quote} [1]" if quote else "No relevant documents found.",
            "citations": [citation] if quote else [],
        }
        return _ChatResponse(json.dumps(payload, ensure_ascii=False))

    monkeypatch.setattr(rag.openai_client().chat.completions, "create", create)
    return captured


def _pages_containing(pages: list[dict], quote: str) -> list[int]:
    needle = rag._norm(quote)
    return [p["page"] for p in pages if needle and needle in rag._norm(p.get("text") or "")]


@pytest.fixture
def memory_backend(monkeypatch):
    monkeypatch.setenv("RAG_BACKEND", "memory")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    rag.reset_clients()
    yield
    rag.reset_clients()


@pytest.fixture
def client(memory_backend):
    with TestClient(main.app) as c:
        yield c


def test_query_pdf_citations_include_page_chapter_quote_and_score(client, tmp_path, monkeypatch):
    pdf_path, page_map = _build_fixture(tmp_path)
    ingest = client.post(
        "/ingest/file",
        files={
            "file": ("moby.pdf", pdf_path.read_bytes(), "application/pdf"),
            "page_map": ("moby.json", json.dumps(page_map).encode(), "application/json"),
        },
    )
    assert ingest.status_code == 200
    captured = _install_llm(monkeypatch)

    resp = client.post("/query", json={"question": "Who calls himself Ishmael?", "top_k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"]
    assert body["sources"]

    header = captured["user"]
    assert re.search(r"\[1\] \(source: moby\.pdf, p\. \d+", header)
    cited_source = body["sources"][0]
    if cited_source["page_start"] != cited_source["page_end"]:
        assert f"p. {cited_source['page_start']}-{cited_source['page_end']}" in header
    else:
        assert f"p. {cited_source['page_start']}" in header
    assert cited_source["chapter"]
    assert cited_source["chapter"] in header

    pdf_pages = rag.load_pdf_pages(pdf_path.read_bytes())
    for citation in body["citations"]:
        for field in CITATION_FIELDS:
            assert field in citation
        assert citation["source_id"] >= 1
        assert citation["document"] == "moby.pdf"
        assert isinstance(citation["page_start"], int)
        assert isinstance(citation["page_end"], int)
        assert citation["page_start"] <= citation["page_end"]
        assert citation["chapter"]
        assert citation["quote"]
        assert isinstance(citation["score"], (int, float))
        assert citation["verified"] is True

        source = next(s for s in body["sources"] if s["n"] == citation["source_id"])
        assert citation["document"] == source["source"]
        assert citation["page_start"] == source["page_start"]
        assert citation["page_end"] == source["page_end"]
        assert citation["chapter"] == source["chapter"]
        assert citation["score"] == source["score"]
        assert rag._norm(citation["quote"]) in rag._norm(source["text"])

        fixture_pages = _pages_containing(pdf_pages, citation["quote"])
        if not fixture_pages:
            fixture_pages = _pages_containing(page_map["pages"], citation["quote"])
        assert fixture_pages
        assert any(citation["page_start"] <= page <= citation["page_end"] for page in fixture_pages)

    for source in body["sources"]:
        for field in SOURCE_FIELDS:
            assert field in source
        assert source["source"] == "moby.pdf"
        assert isinstance(source["page_start"], int)
        assert isinstance(source["page_end"], int)
        assert source["chapter"]


def test_model_cannot_invent_page_or_chapter(client, tmp_path, monkeypatch):
    pdf_path, page_map = _build_fixture(tmp_path)
    ingest = client.post(
        "/ingest/file",
        files={
            "file": ("moby.pdf", pdf_path.read_bytes(), "application/pdf"),
            "page_map": ("moby.json", json.dumps(page_map).encode(), "application/json"),
        },
    )
    assert ingest.status_code == 200
    _install_llm(monkeypatch, extra_citation={
        "document": "invented.pdf",
        "page_start": 999,
        "page_end": 1000,
        "chapter": "Invented Chapter",
        "score": 0.0,
        "verified": False,
    })

    resp = client.post("/query", json={"question": "Who calls himself Ishmael?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"]
    citation = body["citations"][0]
    source = next(s for s in body["sources"] if s["n"] == citation["source_id"])
    assert citation["document"] == "moby.pdf"
    assert citation["page_start"] == source["page_start"] != 999
    assert citation["page_end"] == source["page_end"] != 1000
    assert citation["chapter"] == source["chapter"]
    assert citation["chapter"] != "Invented Chapter"
    assert citation["score"] == source["score"]
    assert citation["verified"] is True


def test_text_only_query_returns_null_page_fields(client):
    text = "Customers may request a refund within 30 days of receiving the product."
    ingest = client.post("/ingest", json={"documents": [{"id": "notes.md", "text": text, "source": "notes.md"}]})
    assert ingest.status_code == 200

    resp = client.post("/query", json={"question": "How many days do I have to request a refund?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"]
    assert body["sources"]

    for citation in body["citations"]:
        assert citation["source_id"] >= 1
        assert citation["quote"]
        assert "verified" in citation
        assert citation["document"] == "notes.md"
        assert citation["page_start"] is None
        assert citation["page_end"] is None
        assert citation["chapter"] is None
        assert isinstance(citation["score"], (int, float))

    for source in body["sources"]:
        assert source["n"] >= 1
        assert source["id"]
        assert source["source"] == "notes.md"
        assert "score" in source
        assert source["text"]
        assert source["page_start"] is None
        assert source["page_end"] is None
        assert source["chapter"] is None
        assert _norm(text) in _norm(source["text"]) or _norm(source["text"]) in _norm(text)
