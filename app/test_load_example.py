"""Offline tests for loading the Moby-Dick example into the in-memory index."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
import rag
from memory_backend import memory_index

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "moby_dick" / "pg2701_excerpt.txt"
README = ROOT / "README.md"
SCRIPT = ROOT / "scripts" / "load_example.py"

_SPEC = importlib.util.spec_from_file_location("load_example", SCRIPT)
assert _SPEC and _SPEC.loader
load_example_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(load_example_mod)
DOC_ID = load_example_mod.DOC_ID
load_example = load_example_mod.load_example

CITATION_FIELDS = ("source_id", "document", "page_start", "page_end", "chapter", "quote", "score", "verified")
SOURCE_FIELDS = ("n", "id", "source", "score", "text", "page_start", "page_end", "chapter")
RESPONSE_FIELDS = ("answer", "citations", "unsupported_markers", "verified", "sources")


def _stored(doc_id: str) -> list[dict]:
    prefix = f"{rag._vid(doc_id)}#"
    rows = [rec["metadata"] for vid, rec in memory_index()._store.items() if vid.startswith(prefix)]
    return sorted(rows, key=lambda m: m["chunk"])


def _readme_example_response() -> dict:
    text = README.read_text(encoding="utf-8")
    marker = '"document": "moby-dick"'
    pos = text.find(marker)
    assert pos >= 0, "README is missing a Moby-Dick /query example with document moby-dick"
    start = text.rfind("```json", 0, pos)
    end = text.find("```", pos)
    assert start >= 0 and end > start
    blob = text[start + len("```json") : end].strip()
    return json.loads(blob)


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


def test_load_example_indexes_moby_dick_with_page_and_chapter(memory_backend, tmp_path):
    pdf_path = tmp_path / "moby_dick.pdf"
    map_path = tmp_path / "moby_dick_pages.json"
    result = load_example(input_path=FIXTURE, pdf_path=pdf_path, map_path=map_path)
    assert result["id"] == DOC_ID == "moby-dick"
    assert result["chunks"] >= 1
    assert pdf_path.is_file() and map_path.is_file()

    stored = _stored("moby-dick")
    assert stored
    assert result["chunks"] == len(stored)
    page_map = json.loads(map_path.read_text(encoding="utf-8"))
    for meta in stored:
        assert meta["doc_id"] == "moby-dick"
        assert meta["source"] == "moby-dick"
        assert None not in meta.values()
        assert isinstance(meta["page_start"], int) and isinstance(meta["page_end"], int)
        assert 1 <= meta["page_start"] <= meta["page_end"] <= page_map["page_count"]
        assert meta["chapter"]
    ishmael = [m for m in stored if "Call me Ishmael" in m["text"]]
    assert ishmael
    opening = [m for m in ishmael if "Call me Ishmael" in m["text"]]
    assert any(str(m["chapter"]).startswith("CHAPTER 1.") for m in opening)


def test_load_example_reuses_existing_pdf_and_map(memory_backend, tmp_path):
    pdf_path = tmp_path / "moby_dick.pdf"
    map_path = tmp_path / "moby_dick_pages.json"
    first = load_example(input_path=FIXTURE, pdf_path=pdf_path, map_path=map_path)
    pdf_bytes = pdf_path.read_bytes()
    rag.reset_clients()
    second = load_example(pdf_path=pdf_path, map_path=map_path)
    assert second["id"] == "moby-dick"
    assert second["chunks"] == first["chunks"]
    assert pdf_path.read_bytes() == pdf_bytes
    assert _stored("moby-dick")


def test_load_example_cli_offline_with_fixture(tmp_path):
    pdf_path = tmp_path / "cli.pdf"
    map_path = tmp_path / "cli.json"
    env = os.environ.copy()
    env["RAG_BACKEND"] = "memory"
    env.pop("OPENAI_API_KEY", None)
    env.pop("PINECONE_API_KEY", None)
    proc = subprocess.run(
        [
            sys.executable, "-m", "scripts.load_example",
            "--input", str(FIXTURE),
            "--pdf", str(pdf_path),
            "--map", str(map_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "indexed moby-dick" in proc.stdout
    assert pdf_path.is_file() and map_path.is_file()
    page_map = json.loads(map_path.read_text(encoding="utf-8"))
    assert page_map["page_count"] >= 2
    assert "Call me Ishmael" in "\n".join(p["text"] for p in page_map["pages"])


def test_loaded_example_query_citations_match_schema(client, tmp_path):
    pdf_path = tmp_path / "moby_dick.pdf"
    map_path = tmp_path / "moby_dick_pages.json"
    load_example(input_path=FIXTURE, pdf_path=pdf_path, map_path=map_path)

    resp = client.post("/query", json={"question": "How does the book introduce Ishmael?"})
    assert resp.status_code == 200
    body = resp.json()
    for field in RESPONSE_FIELDS:
        assert field in body
    assert body["citations"]
    assert body["sources"]
    for citation in body["citations"]:
        for field in CITATION_FIELDS:
            assert field in citation
        assert citation["document"] == "moby-dick"
        assert isinstance(citation["page_start"], int)
        assert isinstance(citation["page_end"], int)
        assert citation["chapter"]
        assert citation["quote"]
        assert isinstance(citation["score"], (int, float))
        assert citation["verified"] is True
    for source in body["sources"]:
        for field in SOURCE_FIELDS:
            assert field in source
        assert source["source"] == "moby-dick"
        assert isinstance(source["page_start"], int)
        assert source["chapter"]

    example = _readme_example_response()
    assert set(example) == set(body)
    assert example["citations"] and example["sources"]
    assert set(example["citations"][0]) == set(body["citations"][0])
    assert set(example["sources"][0]) == set(body["sources"][0])
    for field in CITATION_FIELDS:
        assert field in example["citations"][0]
    for field in SOURCE_FIELDS:
        assert field in example["sources"][0]
    assert example["citations"][0]["document"] == "moby-dick"
    assert "Call me Ishmael" in example["citations"][0]["quote"]
    readme = README.read_text(encoding="utf-8")
    assert "python -m scripts.load_example" in readme
    assert "generated paginated PDF" in readme
    assert re.search(r"Call me Ishmael", readme)
    assert "Captain Ahab" in readme
    assert "Pequod" in readme
