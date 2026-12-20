#!/usr/bin/env python3
"""Build a reproducible paginated Moby-Dick PDF from Project Gutenberg #2701.

The script downloads the public-domain UTF-8 text (or reads a local copy),
strips Project Gutenberg header/footer boilerplate, keeps the book from
ETYMOLOGY through the Epilogue, and writes:

  * a paginated PDF with fixed page size, font, font size, margins, and
    lines per page, plus a 1-based page number on every page
  * a sidecar JSON page map with per-page text and chapter assignments

The same input always produces the same page count and the same text on
each page. PDF metadata is frozen so repeated runs are byte-stable when
the installed ReportLab version is unchanged.

Usage:
  python scripts/build_moby_dick.py
  python scripts/build_moby_dick.py --input tests/fixtures/moby_dick/pg2701_excerpt.txt
  python scripts/build_moby_dick.py --input /path/to/pg2701.txt \\
      --pdf out/moby_dick.pdf --map out/moby_dick_pages.json

Options:
  --input PATH   Local Gutenberg (or already cleaned) UTF-8 text. If omitted,
                 ebook #2701 is downloaded from gutenberg.org.
  --pdf PATH     Output PDF path (default: out/moby_dick.pdf).
  --map PATH     Output sidecar JSON path (default: out/moby_dick_pages.json).

Offline tests use --input and never touch the network. The full PDF and
page map are generated artifacts and are not committed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/2701/pg2701.txt"
GUTENBERG_UA = "RAG-Pipeline-with-Hybrid-Search/1.0 (Moby-Dick PDF builder)"

# Fixed layout so page breaks stay reproducible across machines.
PAGE_WIDTH, PAGE_HEIGHT = letter
MARGIN_LEFT = 72
MARGIN_RIGHT = 72
MARGIN_TOP = 72
MARGIN_BOTTOM = 72
FONT_NAME = "Times-Roman"
FONT_SIZE = 11
LINE_HEIGHT = 14
LINES_PER_PAGE = 46
PAGE_NUMBER_SIZE = 10

START_RE = re.compile(
    r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b.*\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
END_RE = re.compile(
    r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b.*\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
HEADING_RE = re.compile(
    r"^(?:CHAPTER\s+\d+\..*|ETYMOLOGY\.?|EXTRACTS\b.*|EPILOGUE\.?)$",
    re.IGNORECASE,
)
USABLE_WIDTH = PAGE_WIDTH - MARGIN_LEFT - MARGIN_RIGHT


def download_gutenberg(url: str = GUTENBERG_URL) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": GUTENBERG_UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    return raw.decode("utf-8")


def strip_gutenberg(text: str) -> str:
    """Drop the Gutenberg header, footer, and license; keep the ebook body."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start = START_RE.search(text)
    if start:
        text = text[start.end() :]
        if text.startswith("\n"):
            text = text[1:]
    end = END_RE.search(text)
    if end:
        text = text[: end.start()]
    return text.strip("\n") + "\n"


def extract_book_body(text: str) -> str:
    """Keep the novel from the body ETYMOLOGY (or CHAPTER 1) through the end.

    Title page, CONTENTS, and transcriber notes sit between the Gutenberg
    START marker and the real ETYMOLOGY heading, so they are skipped.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start = None
    for i, line in enumerate(lines):
        if line.strip().upper().rstrip(".") == "ETYMOLOGY":
            window = "\n".join(lines[i : i + 8]).lower()
            if "consumptive usher" in window:
                start = i
                break
    if start is None:
        for i, line in enumerate(lines):
            if re.match(r"^CHAPTER\s+1\.", line.strip(), re.IGNORECASE):
                window = "\n".join(lines[i : i + 6])
                if "Call me Ishmael" in window:
                    start = i
                    break
    if start is None:
        start = 0
    body = lines[start:]
    while body and not body[-1].strip():
        body.pop()
    return "\n".join(body) + "\n"


def heading_title(line: str) -> str | None:
    stripped = line.strip()
    if stripped and HEADING_RE.match(stripped):
        return re.sub(r"\s+", " ", stripped)
    return None


def to_pdf_text(text: str) -> str:
    """Times-Roman is WinAnsi; replace the few glyphs outside that encoding."""
    return text.encode("cp1252", "replace").decode("cp1252")


def wrap_line(text: str, font: str = FONT_NAME, size: int = FONT_SIZE, width: float = USABLE_WIDTH) -> list[str]:
    if text == "":
        return [""]
    if pdfmetrics.stringWidth(text, font, size) <= width:
        return [text]
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if current == "" else f"{current} {word}"
        if pdfmetrics.stringWidth(trial, font, size) <= width:
            current = trial
            continue
        if current:
            lines.append(current)
            current = ""
        chunk = word
        while chunk and pdfmetrics.stringWidth(chunk, font, size) > width:
            cut = _max_prefix(chunk, font, size, width)
            lines.append(chunk[:cut])
            chunk = chunk[cut:]
        current = chunk
    if current or not lines:
        lines.append(current)
    return lines


def _max_prefix(word: str, font: str, size: int, width: float) -> int:
    lo, hi = 1, len(word)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if pdfmetrics.stringWidth(word[:mid], font, size) <= width:
            lo = mid
        else:
            hi = mid - 1
    return max(lo, 1)


def paginate(body: str) -> tuple[list[dict], list[dict]]:
    """Lay the cleaned body onto fixed pages and record chapter starts."""
    source_lines = body.splitlines()
    pages: list[dict] = []
    chapters: list[dict] = []
    page_lines: list[str] = []
    page_chapters: list[str] = []
    current_chapter: str | None = None
    page_start_chapter: str | None = None

    def flush() -> None:
        nonlocal page_lines, page_chapters, page_start_chapter
        if not page_lines and pages:
            return
        page_no = len(pages) + 1
        assigned = list(page_chapters)
        if not assigned and page_start_chapter:
            assigned = [page_start_chapter]
        ordered = []
        if page_start_chapter:
            ordered.append(page_start_chapter)
        for title in assigned:
            if title not in ordered:
                ordered.append(title)
        pages.append(
            {
                "page": page_no,
                "chapter": page_start_chapter,
                "chapters": ordered,
                "text": "\n".join(page_lines),
                "_lines": list(page_lines),
            }
        )
        page_lines = []
        page_chapters = []
        page_start_chapter = current_chapter

    i = 0
    while i < len(source_lines):
        raw = source_lines[i]
        title = heading_title(raw)
        render_lines = [raw.rstrip()]
        if title:
            if (
                title.upper().startswith("CHAPTER")
                and not title.endswith((".", "!", "?"))
                and i + 1 < len(source_lines)
            ):
                nxt = source_lines[i + 1].strip()
                if nxt and heading_title(source_lines[i + 1]) is None:
                    title = f"{title} {nxt}"
                    render_lines.append(source_lines[i + 1].rstrip())
                    i += 1
            current_chapter = title
        elif page_start_chapter is None and current_chapter:
            page_start_chapter = current_chapter

        heading_placed = False
        for src in render_lines:
            pdf_src = to_pdf_text(src)
            for wrapped in wrap_line(pdf_src):
                if len(page_lines) >= LINES_PER_PAGE:
                    flush()
                    if page_start_chapter is None:
                        page_start_chapter = current_chapter
                if title and not heading_placed:
                    if page_start_chapter is None:
                        page_start_chapter = title
                    if title not in page_chapters:
                        page_chapters.append(title)
                    chapters.append({"title": title, "start_page": len(pages) + 1})
                    heading_placed = True
                page_lines.append(wrapped)
        i += 1

    if page_lines or not pages:
        flush()
    return pages, chapters


def render_pdf(pages: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(path), pagesize=letter, invariant=1)
    canvas.setTitle("Moby-Dick; or, The Whale")
    canvas.setAuthor("Herman Melville")
    canvas.setSubject("Project Gutenberg ebook #2701, paginated for reproducible citations")
    canvas.setCreator("scripts/build_moby_dick.py")
    top = PAGE_HEIGHT - MARGIN_TOP
    for page in pages:
        y = top - FONT_SIZE
        canvas.setFont(FONT_NAME, FONT_SIZE)
        for line in page["_lines"]:
            canvas.drawString(MARGIN_LEFT, y, line)
            y -= LINE_HEIGHT
        canvas.setFont(FONT_NAME, PAGE_NUMBER_SIZE)
        canvas.drawCentredString(PAGE_WIDTH / 2.0, MARGIN_BOTTOM / 2.0, str(page["page"]))
        canvas.showPage()
    canvas.save()


def build_page_map(pages: list[dict], chapters: list[dict]) -> dict:
    return {
        "source": "Project Gutenberg ebook #2701",
        "page_count": len(pages),
        "layout": {
            "page_size": "letter",
            "font": FONT_NAME,
            "font_size": FONT_SIZE,
            "line_height": LINE_HEIGHT,
            "lines_per_page": LINES_PER_PAGE,
            "margins": {
                "left": MARGIN_LEFT,
                "right": MARGIN_RIGHT,
                "top": MARGIN_TOP,
                "bottom": MARGIN_BOTTOM,
            },
        },
        "pages": [
            {
                "page": page["page"],
                "chapter": page["chapter"],
                "chapters": page["chapters"],
                "text": page["text"],
            }
            for page in pages
        ],
        "chapters": chapters,
    }


def build(text: str, pdf_path: Path, map_path: Path) -> dict:
    body = extract_book_body(strip_gutenberg(text))
    pages, chapters = paginate(body)
    if not pages:
        raise SystemExit("no pages produced from input text")
    render_pdf(pages, pdf_path)
    page_map = build_page_map(pages, chapters)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.write_text(json.dumps(page_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return page_map


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a paginated Moby-Dick PDF and page/chapter map.")
    parser.add_argument("--input", type=Path, help="Local UTF-8 text path (skips download)")
    parser.add_argument("--pdf", type=Path, default=Path("out/moby_dick.pdf"), help="Output PDF path")
    parser.add_argument("--map", type=Path, default=Path("out/moby_dick_pages.json"), help="Output JSON page map")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input:
        text = args.input.read_text(encoding="utf-8")
    else:
        text = download_gutenberg()
    page_map = build(text, args.pdf, args.map)
    print(f"wrote {args.pdf} ({page_map['page_count']} pages) and {args.map}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
