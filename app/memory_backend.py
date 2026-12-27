"""Offline stand-ins for OpenAI embeddings/chat and Pinecone index/rerank.

Selected by RAG_BACKEND=memory. No API keys, model downloads, or network.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter

from pythainlp.tokenize import word_tokenize as thai_words

EMBED_DIM = int(os.getenv("EMBED_DIM", "1536"))
_THAI = "\u0E00-\u0E7F"
_THAI_RUN = re.compile(f"([{_THAI}]+)")
_EN_TOK = re.compile(r"[a-z0-9]+")
_SOURCE_HEAD = re.compile(r"\[(\d+)\] \(source: .*?\)\n")
MIN_QUOTE = 8


def tokenize(text: str) -> list[str]:
    """English: lowercase alphanumeric tokens. Thai: PyThaiNLP newmm. No NLTK."""
    tokens: list[str] = []
    for i, part in enumerate(_THAI_RUN.split(text)):
        if i % 2:
            tokens += [w for w in thai_words(part, engine="newmm", keep_whitespace=False) if w.strip()]
        elif part.strip():
            tokens += _EN_TOK.findall(part.lower())
    return tokens


def _norm(s: str) -> str:
    return re.sub(rf"[^\w{_THAI}]+", "", s.lower())


def _hash32(token: str) -> int:
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "little")


def hashed_embedding(text: str, dim: int = EMBED_DIM) -> list[float]:
    vec = [0.0] * dim
    for tok in tokenize(text):
        digest = hashlib.sha256(tok.encode()).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def _sparse(text: str) -> dict:
    counts = Counter(_hash32(tok) for tok in tokenize(text))
    indices = sorted(counts)
    return {"indices": indices, "values": [float(counts[i]) for i in indices]}


class LocalBM25:
    """Hashed term-frequency sparse encoder. Same shape as pinecone-text BM25."""

    def encode_documents(self, texts: list[str] | str):
        if isinstance(texts, str):
            return _sparse(texts)
        return [_sparse(t) for t in texts]

    def encode_queries(self, texts: list[str] | str):
        return self.encode_documents(texts)


class _ListItem:
    def __init__(self, id: str):
        self.id = id


class _Match:
    def __init__(self, id: str, score: float, metadata: dict):
        self.id = id
        self.score = score
        self.metadata = metadata


class _QueryResponse:
    def __init__(self, matches: list[_Match]):
        self.matches = matches


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sparse_dot(query: dict | None, doc: dict | None) -> float:
    if not query or not doc:
        return 0.0
    q = dict(zip(query.get("indices") or [], query.get("values") or []))
    return sum(q.get(i, 0.0) * v for i, v in zip(doc.get("indices") or [], doc.get("values") or []))


class MemoryIndex:
    """In-process stand-in for the Pinecone calls ingest, retrieve, and delete use."""

    def __init__(self):
        self._store: dict[str, dict] = {}

    def upsert(self, *, vectors, **_k):
        for v in vectors:
            self._store[v["id"]] = {
                "values": list(v["values"]),
                "sparse_values": v.get("sparse_values") or {"indices": [], "values": []},
                "metadata": dict(v.get("metadata") or {}),
            }
        return {"upserted_count": len(vectors)}

    def list(self, *, prefix: str | None = None, **_k):
        ids = sorted(i for i in self._store if prefix is None or i.startswith(prefix))
        if ids:
            yield [_ListItem(i) for i in ids]

    def delete(self, *, ids, **_k):
        for i in ids:
            self._store.pop(i, None)

    def query(self, *, vector=None, sparse_vector=None, top_k: int, include_metadata: bool = False, **_k):
        scored = []
        for vid, rec in self._store.items():
            score = 0.0
            if vector is not None:
                score += _dot(vector, rec["values"])
            score += _sparse_dot(sparse_vector, rec["sparse_values"])
            meta = rec["metadata"] if include_metadata else {}
            scored.append(_Match(vid, score, meta))
        scored.sort(key=lambda m: m.score, reverse=True)
        return _QueryResponse(scored[:top_k])


_INDEX = MemoryIndex()


def memory_index() -> MemoryIndex:
    return _INDEX


def reset_store() -> None:
    _INDEX._store.clear()


class _Ranked:
    def __init__(self, index: int, score: float):
        self.index = index
        self.score = score


class _RerankResult:
    def __init__(self, data: list[_Ranked]):
        self.data = data


class FakeInference:
    def rerank(self, *, model, query, documents, top_n=None, return_documents=False, **_k):
        q = set(tokenize(query))
        ranked = []
        for i, doc in enumerate(documents):
            text = doc if isinstance(doc, str) else doc.get("text", "")
            d = set(tokenize(text))
            score = (len(q & d) / len(q)) if q else 0.0
            ranked.append(_Ranked(i, score))
        ranked.sort(key=lambda r: r.score, reverse=True)
        n = len(ranked) if top_n is None else min(top_n, len(ranked))
        return _RerankResult(ranked[:n])


class FakePinecone:
    def __init__(self):
        self.inference = FakeInference()


class _Embedding:
    def __init__(self, embedding: list[float]):
        self.embedding = embedding


class _EmbedResponse:
    def __init__(self, data: list[_Embedding]):
        self.data = data


class FakeEmbeddings:
    def create(self, *, model, input, **_k):
        texts = input if isinstance(input, list) else [input]
        return _EmbedResponse([_Embedding(hashed_embedding(t)) for t in texts])


def _pick_quote(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return text
    for part in re.split(r"(?<=[.!?])\s+", text):
        piece = part.strip()
        if len(_norm(piece)) >= MIN_QUOTE:
            return piece
    if len(_norm(text)) >= MIN_QUOTE:
        return text
    return text


def _source_one(user_content: str) -> str:
    # answer() builds: "Sources:\n[1] (source: ..., p. N, Chapter ...)\n{text}\n\n[2] ..."
    body = user_content.split("Sources:\n", 1)[-1]
    body = body.rsplit("\n\nQuestion:", 1)[0]
    matches = list(_SOURCE_HEAD.finditer(body))
    if not matches:
        return body.strip()
    start = matches[0].end()
    end = matches[1].start() if len(matches) > 1 else len(body)
    return body[start:end].strip()


class _Msg:
    def __init__(self, content: str):
        self.content = content


class _Choice:
    def __init__(self, content: str):
        self.message = _Msg(content)


class _ChatResponse:
    def __init__(self, content: str):
        self.choices = [_Choice(content)]


class FakeCompletions:
    def create(self, *, model, messages, **_k):
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        quote = _pick_quote(_source_one(user))
        payload = {
            "answer": f"{quote} [1]" if quote else "No relevant documents found.",
            "citations": [{"source_id": 1, "quote": quote}] if quote else [],
        }
        return _ChatResponse(json.dumps(payload, ensure_ascii=False))


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


class FakeOpenAI:
    def __init__(self):
        self.embeddings = FakeEmbeddings()
        self.chat = FakeChat()
