"""Offline PDF ingest tests: page loader, page/chapter chunk metadata, /ingest/file."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
import rag
from memory_backend import memory_index

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "moby_dick" / "pg2701_excerpt.txt"
SCRIPT = ROOT / "scripts" / "build_moby_dick.py"

_SPEC = importlib.util.spec_from_file_location("build_moby_dick", SCRIPT)
assert _SPEC and _SPEC.loader
build_moby_dick = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_moby_dick)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _build_fixture(tmp_path: Path) -> tuple[Path, dict]:
    pdf_path = tmp_path / "moby.pdf"
    map_path = tmp_path / "moby.json"
    page_map = build_moby_dick.build(FIXTURE.read_text(encoding="utf-8"), pdf_path, map_path)
    return pdf_path, page_map


def _stored(doc_id: str) -> list[dict]:
    prefix = f"{rag._vid(doc_id)}#"
    rows = [rec["metadata"] for vid, rec in memory_index()._store.items() if vid.startswith(prefix)]
    return sorted(rows, key=lambda m: m["chunk"])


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


def test_load_pdf_pages_are_one_based(tmp_path):
    pdf_path, page_map = _build_fixture(tmp_path)
    pages = rag.load_pdf_pages(pdf_path.read_bytes())
    assert [p["page"] for p in pages] == list(range(1, page_map["page_count"] + 1))
    assert all(p["text"].strip() for p in pages)
    assert "Call me Ishmael" in pages[2]["text"]
    assert rag.is_pdf(pdf_path.read_bytes())
    assert not rag.is_pdf(b"plain text")


def test_chunk_pages_records_range_and_cross_page_span():
    pages = [
        {"page": 1, "text": "Alpha starts here. " + "More alpha words follow. " * 12},
        {"page": 2, "text": "Beta continues here. " + "More beta words follow. " * 12},
    ]
    chunks = rag.chunk_pages(pages, max_tokens=40, overlap=8)
    assert chunks
    assert all(c["page_start"] <= c["page_end"] for c in chunks)
    assert all(1 <= c["page_start"] <= 2 and 1 <= c["page_end"] <= 2 for c in chunks)
    assert any(c["page_start"] == 1 and c["page_end"] == 2 for c in chunks)
    assert all("chapter" not in c for c in chunks)
    # plain-text chunker still returns strings
    assert all(isinstance(c, str) for c in rag.chunk_text("Alpha starts here.\n\nBeta continues here."))


def test_chunk_pages_attaches_chapter_from_sidecar(tmp_path):
    pdf_path, page_map = _build_fixture(tmp_path)
    pages = rag.load_pdf_pages(pdf_path.read_bytes())
    chunks = rag.chunk_pages(pages, page_map=page_map)
    assert chunks
    titles = {c["title"] for c in page_map["chapters"]}
    assert all(c.get("chapter") in titles for c in chunks)
    ishmael = [c for c in chunks if "Call me Ishmael" in c["text"]]
    assert ishmael
    assert all(c["page_start"] <= 3 <= c["page_end"] for c in ishmael)
    opening = [c for c in ishmael if c["text"].lstrip().startswith("Call me Ishmael")]
    assert opening
    assert all(str(c["chapter"]).startswith("CHAPTER 1.") for c in opening)
    carpet = [c for c in chunks if "carpet-bag" in c["text"]]
    assert carpet
    assert all("CHAPTER 2." in str(c["chapter"]) or str(c["chapter"]).startswith("CHAPTER 1.") for c in carpet)


def test_chunk_page_range_matches_fixture_pages(tmp_path):
    pdf_path, _ = _build_fixture(tmp_path)
    pages = rag.load_pdf_pages(pdf_path.read_bytes())
    chunks = rag.chunk_pages(pages)
    assert chunks
    by_page = {p["page"]: _norm(p["text"]) for p in pages}
    for chunk in chunks:
        window = " ".join(by_page[n] for n in range(chunk["page_start"], chunk["page_end"] + 1))
        tokens = [t for t in _norm(chunk["text"]).split() if len(t) > 4][:8]
        assert tokens
        assert any(tok in window for tok in tokens)


def test_ingest_pdf_stores_page_and_chapter_metadata(memory_backend, tmp_path):
    pdf_path, page_map = _build_fixture(tmp_path)
    pages = rag.load_pdf_pages(pdf_path.read_bytes())
    n = rag.ingest("moby.pdf", "", "moby.pdf", pages=pages, page_map=page_map)
    stored = _stored("moby.pdf")
    assert n == len(stored) >= 1
    for meta in stored:
        assert None not in meta.values()
        assert isinstance(meta["page_start"], int) and isinstance(meta["page_end"], int)
        assert 1 <= meta["page_start"] <= meta["page_end"] <= page_map["page_count"]
        assert meta["chapter"]
    ishmael = [m for m in stored if "Call me Ishmael" in m["text"]]
    assert ishmael
    assert all(m["page_start"] <= 3 <= m["page_end"] for m in ishmael)
    opening = [m for m in ishmael if m["text"].lstrip().startswith("Call me Ishmael")]
    assert opening
    assert all(str(m["chapter"]).startswith("CHAPTER 1.") for m in opening)


def test_plain_text_ingest_has_no_page_fields(memory_backend):
    n = rag.ingest("notes.md", "Customers may request a refund within 30 days.", "notes.md")
    stored = _stored("notes.md")
    assert n == len(stored) >= 1
    for meta in stored:
        assert "page_start" not in meta
        assert "page_end" not in meta
        assert "chapter" not in meta
        assert meta["text"]


def test_ingest_file_pdf_upload_stores_pages(client, tmp_path):
    pdf_path, page_map = _build_fixture(tmp_path)
    resp = client.post(
        "/ingest/file",
        files={"file": ("moby.pdf", pdf_path.read_bytes(), "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.json()["chunks"]["moby.pdf"] >= 1
    stored = _stored("moby.pdf")
    assert stored
    for meta in stored:
        assert None not in meta.values()
        assert 1 <= meta["page_start"] <= meta["page_end"] <= page_map["page_count"]
        assert "chapter" not in meta
    ishmael = [m for m in stored if "Call me Ishmael" in m["text"]]
    assert ishmael
    assert all(m["page_start"] <= 3 <= m["page_end"] for m in ishmael)


def test_ingest_file_pdf_with_page_map_stores_chapter(client, tmp_path):
    pdf_path, page_map = _build_fixture(tmp_path)
    resp = client.post(
        "/ingest/file",
        files={
            "file": ("moby.pdf", pdf_path.read_bytes(), "application/pdf"),
            "page_map": ("moby.json", json.dumps(page_map).encode(), "application/json"),
        },
    )
    assert resp.status_code == 200
    stored = _stored("moby.pdf")
    assert stored
    assert all(m.get("chapter") for m in stored)
    ishmael = [m for m in stored if "Call me Ishmael" in m["text"]]
    assert ishmael
    opening = [m for m in ishmael if m["text"].lstrip().startswith("Call me Ishmael")]
    assert opening
    assert all(str(m["chapter"]).startswith("CHAPTER 1.") for m in opening)


def test_ingest_file_unsupported_binary_is_415(client):
    resp = client.post("/ingest/file", files={"file": ("bad.bin", b"\xff\xfe\x00\x01", "application/octet-stream")})
    assert resp.status_code == 415
    assert _stored("bad.bin") == []


def test_ingest_file_plain_text_unchanged(client):
    text = "นโยบายการคืนสินค้าภายใน 30 วัน"
    resp = client.post("/ingest/file", files={"file": ("คู่มือ.md", text.encode(), "text/markdown")})
    assert resp.status_code == 200
    stored = _stored("คู่มือ.md")
    assert stored
    assert all("page_start" not in m and "chapter" not in m for m in stored)
    assert any(text in m["text"] for m in stored)


def test_ingest_file_pdf_over_10mb_is_413(client):
    payload = b"%PDF" + b"a" * (10 * 1024 * 1024)
    resp = client.post("/ingest/file", files={"file": ("big.pdf", payload, "application/pdf")})
    assert resp.status_code == 413
