#!/usr/bin/env python3
"""Load the paginated Moby-Dick example into the RAG index.

Builds (or reuses) the PDF and page map from scripts/build_moby_dick.py,
then ingests them through the same PDF page loader and page/chapter
metadata path as POST /ingest/file. The document id is always ``moby-dick``.

Usage:
  python -m scripts.load_example
  python -m scripts.load_example --input tests/fixtures/moby_dick/pg2701_excerpt.txt
  python -m scripts.load_example --pdf out/moby_dick.pdf --map out/moby_dick_pages.json

Options:
  --input PATH   Local Gutenberg (or fixture) UTF-8 text. Skips download and
                 rebuilds the PDF + page map from this file.
  --pdf PATH     Paginated PDF path (default: out/moby_dick.pdf).
  --map PATH     Sidecar JSON page map (default: out/moby_dick_pages.json).

If --input is omitted and both --pdf and --map already exist, those files
are reused. Otherwise the builder downloads Project Gutenberg ebook #2701
(or reads --input) and writes the PDF and page map.

Set RAG_BACKEND=memory to ingest offline with no API keys. The in-memory
index lives in the current process, so tests call load_example() directly.
A normal run writes to the configured Pinecone index used by the API.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
SCRIPTS = Path(__file__).resolve().parent
for _path in (str(ROOT), str(APP), str(SCRIPTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_moby_dick  # noqa: E402
import rag  # noqa: E402

DOC_ID = "moby-dick"
DEFAULT_PDF = Path("out/moby_dick.pdf")
DEFAULT_MAP = Path("out/moby_dick_pages.json")


def prepare_corpus(
    *,
    input_path: Path | None = None,
    pdf_path: Path = DEFAULT_PDF,
    map_path: Path = DEFAULT_MAP,
) -> tuple[Path, Path]:
    """Return PDF and page-map paths, building them when needed."""
    reuse = input_path is None and pdf_path.is_file() and map_path.is_file()
    if reuse:
        return pdf_path, map_path
    if input_path is not None:
        text = input_path.read_text(encoding="utf-8")
    else:
        text = build_moby_dick.download_gutenberg()
    build_moby_dick.build(text, pdf_path, map_path)
    return pdf_path, map_path


def load_example(
    *,
    input_path: Path | None = None,
    pdf_path: Path = DEFAULT_PDF,
    map_path: Path = DEFAULT_MAP,
    doc_id: str = DOC_ID,
) -> dict:
    """Build or read the example PDF and ingest it as ``doc_id`` (default moby-dick)."""
    pdf_path, map_path = prepare_corpus(input_path=input_path, pdf_path=pdf_path, map_path=map_path)
    data = pdf_path.read_bytes()
    if not rag.is_pdf(data):
        raise SystemExit(f"{pdf_path} is not a PDF")
    page_map = json.loads(map_path.read_text(encoding="utf-8"))
    if not isinstance(page_map, dict):
        raise SystemExit(f"{map_path} must be a JSON object")
    chunks = rag.ingest_pdf(doc_id, data, doc_id, page_map=page_map)
    return {
        "id": doc_id,
        "chunks": chunks,
        "pdf": str(pdf_path),
        "map": str(map_path),
        "pages": page_map.get("page_count"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load the paginated Moby-Dick example into the RAG index.")
    parser.add_argument("--input", type=Path, help="Local UTF-8 text path (skips download)")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Paginated PDF path")
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP, help="Sidecar JSON page map")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = load_example(input_path=args.input, pdf_path=args.pdf, map_path=args.map)
    print(
        f"indexed {result['id']} ({result['chunks']} chunks, {result['pages']} pages) "
        f"from {result['pdf']} and {result['map']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
