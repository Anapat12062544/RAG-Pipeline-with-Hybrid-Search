"""Offline tests for the reproducible Moby-Dick PDF builder. No network."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "moby_dick" / "pg2701_excerpt.txt"
SCRIPT = ROOT / "scripts" / "build_moby_dick.py"

_SPEC = importlib.util.spec_from_file_location("build_moby_dick", SCRIPT)
assert _SPEC and _SPEC.loader
build_moby_dick = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_moby_dick)

BOILERPLATE = (
    "Project Gutenberg License",
    "www.gutenberg.org",
    "*** START OF THE PROJECT GUTENBERG",
    "*** END OF THE PROJECT GUTENBERG",
    "This eBook is for the use of anyone anywhere",
    "Original Transcriber",
    "CONTENTS",
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_pages(pdf_path: Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    return [(page.extract_text() or "") for page in reader.pages]


def _build(tmp_path: Path, stem: str) -> tuple[Path, Path, dict]:
    pdf_path = tmp_path / f"{stem}.pdf"
    map_path = tmp_path / f"{stem}.json"
    page_map = build_moby_dick.build(FIXTURE.read_text(encoding="utf-8"), pdf_path, map_path)
    return pdf_path, map_path, page_map


def test_strip_gutenberg_and_skip_front_matter():
    raw = FIXTURE.read_text(encoding="utf-8")
    stripped = build_moby_dick.strip_gutenberg(raw)
    body = build_moby_dick.extract_book_body(stripped)
    assert "Project Gutenberg License" not in stripped
    assert "*** START OF THE PROJECT GUTENBERG" not in stripped
    assert "*** END OF THE PROJECT GUTENBERG" not in stripped
    assert body.lstrip().startswith("ETYMOLOGY.")
    assert "Call me Ishmael" in body
    assert "CONTENTS" not in body
    assert "Original Transcriber" not in body


def test_build_twice_is_page_identical(tmp_path):
    pdf_a, map_a, page_map_a = _build(tmp_path, "a")
    pdf_b, map_b, page_map_b = _build(tmp_path, "b")
    pages_a = _extract_pages(pdf_a)
    pages_b = _extract_pages(pdf_b)
    assert len(pages_a) == len(pages_b) == page_map_a["page_count"] == page_map_b["page_count"]
    assert pages_a == pages_b
    assert [p["text"] for p in page_map_a["pages"]] == [p["text"] for p in page_map_b["pages"]]
    assert json.loads(map_a.read_text(encoding="utf-8")) == json.loads(map_b.read_text(encoding="utf-8"))
    assert pdf_a.read_bytes() == pdf_b.read_bytes()


def test_gutenberg_boilerplate_absent_from_pages(tmp_path):
    pdf_path, _, page_map = _build(tmp_path, "clean")
    extracted = _extract_pages(pdf_path)
    combined = "\n".join(extracted + [p["text"] for p in page_map["pages"]])
    for needle in BOILERPLATE:
        assert needle not in combined
    assert "Call me Ishmael" in combined
    assert "ETYMOLOGY" in combined


def test_page_map_and_pdf_agree_on_pages_and_chapters(tmp_path):
    pdf_path, map_path, page_map = _build(tmp_path, "map")
    extracted = _extract_pages(pdf_path)
    saved = json.loads(map_path.read_text(encoding="utf-8"))
    assert saved == page_map
    assert page_map["page_count"] == len(extracted) == len(page_map["pages"])
    assert page_map["page_count"] >= 2

    titles = [c["title"] for c in page_map["chapters"]]
    assert titles[0].startswith("ETYMOLOGY")
    assert any(t.startswith("EXTRACTS") for t in titles)
    assert any(t.startswith("CHAPTER 1.") for t in titles)
    assert any(t.startswith("CHAPTER 2.") for t in titles)
    assert any(t.upper().startswith("EPILOGUE") for t in titles)

    for i, page in enumerate(page_map["pages"], start=1):
        assert page["page"] == i
        assert page["chapter"]
        assert page["chapters"]
        assert page["chapter"] in page["chapters"] or page["chapter"] == page["chapters"][0]
        pdf_text = extracted[i - 1]
        assert str(i) in pdf_text
        # sidecar text is what was drawn; PDF extraction should recover the same words
        assert _norm(page["text"])
        for token in ("ETYMOLOGY", "Call me Ishmael", "carpet-bag", "Epilogue"):
            if token in page["text"]:
                assert token in pdf_text

    chapter_starts = {c["title"]: c["start_page"] for c in page_map["chapters"]}
    for title, start in chapter_starts.items():
        assert 1 <= start <= page_map["page_count"]
        page = page_map["pages"][start - 1]
        heading = title.split(" (")[0]
        assert heading in page["text"] or title in page["text"]
        assert heading in extracted[start - 1] or title.split(".")[0] in extracted[start - 1]
        assert title in page["chapters"]

    ch1 = next(c for c in page_map["chapters"] if c["title"].startswith("CHAPTER 1."))
    ch1_text = page_map["pages"][ch1["start_page"] - 1]["text"]
    assert "CHAPTER 1. Loomings." in ch1_text
    assert "Call me Ishmael" in extracted[ch1["start_page"] - 1]

    epi = next(c for c in page_map["chapters"] if c["title"].upper().startswith("EPILOGUE"))
    assert "Epilogue" in extracted[epi["start_page"] - 1]
    assert "AND I ONLY AM ESCAPED ALONE TO TELL THEE" in extracted[epi["start_page"] - 1]
