"""HTTP tests for the FastAPI app. No OpenAI, Pinecone, keys, or network."""
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

import main
import rag

# Captured at import: constructing clients is lazy and must not happen here.
_CLIENTS_AT_IMPORT = (
    rag.openai_client.cache_info().currsize,
    rag.pinecone_client.cache_info().currsize,
    rag.index.cache_info().currsize,
)

DOC = {"id": "doc-1", "text": "hello hybrid search"}
QUERY = {"question": "What is hybrid search?"}
_real_delete = rag.delete_document


class _Vec:
    def __init__(self, id):
        self.id = id


class StubIndex:
    """Pinecone stand-in: list pages are iterable items with .id, like ListResponse."""

    def __init__(self, ids):
        self.ids = list(ids)

    def list(self, *, prefix=None, **_k):
        matched = [i for i in self.ids if prefix is None or i.startswith(prefix)]
        for i in matched:
            yield [_Vec(i)]

    def delete(self, *, ids, **_k):
        drop = set(ids)
        self.ids = [i for i in self.ids if i not in drop]


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Stub ingest/answer and drop provider keys so a regression cannot call out."""
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    calls = {"ingest": [], "answer": [], "delete": []}

    def ingest(doc_id, text, source, **_k):
        calls["ingest"].append((doc_id, text, source))
        return len(calls["ingest"])

    def answer(question, top_k=5, alpha=0.5):
        calls["answer"].append((question, top_k, alpha))
        return {"answer": "stub", "citations": [], "verified": False}

    def delete_document(doc_id):
        calls["delete"].append(doc_id)
        return 2

    def refuse(*_a, **_k):
        raise AssertionError("OpenAI/Pinecone client must not be created")

    monkeypatch.setattr(rag, "ingest", ingest)
    monkeypatch.setattr(rag, "answer", answer)
    monkeypatch.setattr(rag, "delete_document", delete_document)
    monkeypatch.setattr(rag, "openai_client", refuse)
    monkeypatch.setattr(rag, "pinecone_client", refuse)
    monkeypatch.setattr(rag, "index", refuse)
    return calls


def test_import_does_not_create_clients():
    assert _CLIENTS_AT_IMPORT == (0, 0, 0)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}


def test_missing_api_key_is_401(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    assert client.post("/ingest", json={"documents": [DOC]}).status_code == 401
    assert client.post("/ingest/file", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 401
    assert client.post("/query", json=QUERY).status_code == 401
    assert client.delete("/documents/doc-1").status_code == 401


def test_wrong_api_key_is_401(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    headers = {"X-API-Key": "wrong-key"}
    assert client.post("/ingest", json={"documents": [DOC]}, headers=headers).status_code == 401
    assert client.post(
        "/ingest/file", files={"file": ("a.txt", b"hi", "text/plain")}, headers=headers
    ).status_code == 401
    assert client.post("/query", json=QUERY, headers=headers).status_code == 401
    assert client.delete("/documents/doc-1", headers=headers).status_code == 401


def test_correct_api_key_is_200(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    headers = {"X-API-Key": "test-key"}
    assert client.post("/ingest", json={"documents": [DOC]}, headers=headers).status_code == 200
    assert client.post(
        "/ingest/file", files={"file": ("a.txt", b"hi", "text/plain")}, headers=headers
    ).status_code == 200
    assert client.post("/query", json=QUERY, headers=headers).status_code == 200
    assert client.delete("/documents/doc-1", headers=headers).status_code == 200


def test_open_when_api_key_unset(client):
    assert client.post("/ingest", json={"documents": [DOC]}).status_code == 200
    assert client.post("/ingest/file", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 200
    assert client.post("/query", json=QUERY).status_code == 200
    assert client.delete("/documents/doc-1").status_code == 200


def test_ingest_returns_chunks_and_passes_source(client, offline):
    resp = client.post("/ingest", json={"documents": [
        {"id": "a", "text": "alpha text", "source": "manual.md"},
        {"id": "b", "text": "beta text"},
    ]})
    assert resp.status_code == 200
    assert resp.json() == {"chunks": {"a": 1, "b": 2}}
    assert offline["ingest"] == [
        ("a", "alpha text", "manual.md"),
        ("b", "beta text", "b"),
    ]


def test_ingest_empty_documents_is_422(client, offline):
    resp = client.post("/ingest", json={"documents": []})
    assert resp.status_code == 422
    assert offline["ingest"] == []


def test_ingest_file_utf8(client, offline):
    text = "นโยบายการคืนสินค้า"
    resp = client.post("/ingest/file", files={"file": ("คู่มือ.md", text.encode(), "text/markdown")})
    assert resp.status_code == 200
    assert resp.json() == {"chunks": {"คู่มือ.md": 1}}
    assert offline["ingest"] == [("คู่มือ.md", text, "คู่มือ.md")]


def test_ingest_file_non_utf8_is_415(client, offline):
    resp = client.post("/ingest/file", files={"file": ("bad.txt", b"\xff\xfe", "application/octet-stream")})
    assert resp.status_code == 415
    assert offline["ingest"] == []


def test_ingest_file_over_10mb_is_413(client, offline):
    payload = b"a" * (10 * 1024 * 1024 + 1)
    resp = client.post("/ingest/file", files={"file": ("big.txt", payload, "text/plain")})
    assert resp.status_code == 413
    assert offline["ingest"] == []


def test_query_defaults_reach_answer(client, offline):
    resp = client.post("/query", json={"question": "How does chunking work?"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "stub"
    assert offline["answer"] == [("How does chunking work?", 5, 0.5)]


@pytest.mark.parametrize("body", [
    {"question": "ok", "top_k": 0},
    {"question": "ok", "top_k": 21},
    {"question": "ok", "alpha": 1.5},
    {"question": ""},
])
def test_query_validation_is_422(client, offline, body):
    resp = client.post("/query", json=body)
    assert resp.status_code == 422
    assert offline["answer"] == []


def test_delete_returns_count(client, offline):
    resp = client.delete("/documents/doc-1")
    assert resp.status_code == 200
    assert resp.json() == {"id": "doc-1", "deleted_chunks": 2}
    assert offline["delete"] == ["doc-1"]


def test_delete_unknown_is_404(client, monkeypatch):
    monkeypatch.setattr(rag, "delete_document", _real_delete)
    stub = StubIndex([])
    monkeypatch.setattr(rag, "index", lambda: stub)
    resp = client.delete("/documents/no-such")
    assert resp.status_code == 404
    assert stub.ids == []


def test_delete_removes_only_that_document_thai_id(client, monkeypatch):
    monkeypatch.setattr(rag, "delete_document", _real_delete)
    thai, other = "คู่มือ.md", "other.md"
    stub = StubIndex([
        f"{rag._vid(thai)}#0",
        f"{rag._vid(thai)}#1",
        f"{rag._vid(other)}#0",
    ])
    monkeypatch.setattr(rag, "index", lambda: stub)
    resp = client.delete("/documents/" + quote(thai, safe=""))
    assert resp.status_code == 200
    assert resp.json() == {"id": thai, "deleted_chunks": 2}
    assert stub.ids == [f"{rag._vid(other)}#0"]
