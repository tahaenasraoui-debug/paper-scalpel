"""Page images of the original PDF, and where on them a cited source is."""

from __future__ import annotations

import re
from pathlib import Path

import fitz

from paper_scalpel.paper_index import _find_headings, normalize_ref, section_key

_LINE_PATTERNS = {
    "table": r"^\W*(?:table|tab\.)\s+{ref}\s*(?:[:.|(]|$)",
    "figure": r"^\W*(?:figure|fig\.)\s+{ref}\s*(?:[:.|(]|$)",
    "equation": r"\({ref}\)\s*$",
}


def page_sizes(pdf_path: Path) -> list[dict[str, float]]:
    with fitz.open(pdf_path) as doc:
        return [{"width": page.rect.width, "height": page.rect.height} for page in doc]


def render_page(pdf_path: Path, page_number: int, width: int) -> bytes | None:
    """PNG of one page (1-based), or None when the PDF has no such page."""
    with fitz.open(pdf_path) as doc:
        if not 1 <= page_number <= doc.page_count:
            return None
        page = doc[page_number - 1]
        zoom = width / page.rect.width
        return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).tobytes("png")


def _lines(page: fitz.Page) -> list[tuple[str, fitz.Rect]]:
    out: list[tuple[str, fitz.Rect]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                out.append((text, fitz.Rect(line["bbox"])))
    return out


def locate_source(pdf_path: Path, kind: str, ref: str) -> dict[str, object] | None:
    """The page and box (as fractions of the page) of a section, table, figure or equation."""
    with fitz.open(pdf_path) as doc:
        if kind == "section" and (key := section_key(ref)) is not None:
            texts = [page.get_text() for page in doc]
            heading = next((h for h in _find_headings("\n".join(texts)) if h.key == key), None)
            if heading is None:
                return None
            number, offset = 0, 0
            while offset + len(texts[number]) < heading.start:
                offset += len(texts[number]) + 1
                number += 1
            title = heading.title[:40]
            pattern = re.compile(rf"(?:^|\s){re.escape(title)}")
            pages = [number]
        else:
            if kind == "section":
                pattern = re.compile(rf"^(?:\d+\.?\s+)?{re.escape(ref.strip())}\b.{{0,12}}$", re.IGNORECASE)
            elif kind in _LINE_PATTERNS:
                wanted = re.escape(normalize_ref(ref)).replace(r"\.", r"\.?")
                pattern = re.compile(_LINE_PATTERNS[kind].format(ref=wanted), re.IGNORECASE)
            else:
                return None
            pages = list(range(doc.page_count))

        for number in pages:
            page = doc[number]
            for text, box in _lines(page):
                if pattern.search(text):
                    row = [b for _, b in _lines(page) if b.y0 < box.y1 - 2 and b.y1 > box.y0 + 2 and abs(b.x1 - box.x0) < 40]
                    for other in row:
                        box |= other  # the number is often its own line, left of the title
                    w, h = page.rect.width, page.rect.height
                    return {"page": number + 1, "box": [box.x0 / w, box.y0 / h, box.x1 / w, box.y1 / h]}
    return None
