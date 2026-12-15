"""Page layout → ordered blocks (headings, paragraphs) with section detection.

None of the 14 PDFs ships bookmarks (`get_toc()` is empty), so headings are
inferred from typography relative to the document's body font size:

    level 1 : size ≥ body + 6       (page titles: "Consolidated Balance Sheet")
    level 2 : size ≥ body + 2
    level 3 : whole line bold, short, at body size (ReNew style, note titles
              such as "17. Borrowings")

Also handled:
* running headers/footers (company name, report title, page numbers) are
  detected as lines that repeat in the top/bottom margin on many pages and
  removed from the body; the header text is kept as `running_header` because
  it often names the part ("Notes to Consolidated Financial Statements").
* multi-column reading order: blocks are grouped into horizontal bands cut by
  full-width blocks; inside a band the left column is read before the right.
* text inside detected tables is skipped (the table is emitted as one block).
"""
from __future__ import annotations

import collections
import re

import pymupdf

from ingest.models import Block
from ingest.textnorm import clean_text, one_line

MARGIN = 0.08            # top/bottom 8% of the page = header/footer zone
_DIGITS = re.compile(r"\d+")
_NOTE_HEADING = re.compile(r"^(?:note\s+)?\d{1,2}(?:\.\d{1,2})?[.)]?\s+[A-Z(][A-Za-z]")


def norm_key(text: str) -> str:
    """Key for repeated-line detection: lower-case, digits removed."""
    return _DIGITS.sub("#", one_line(text).lower())


def _lines(page: pymupdf.Page) -> list[dict]:
    """Flatten the page into text lines with font stats."""
    out = []
    d = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP)
    for b_idx, b in enumerate(d["blocks"]):
        if b.get("type") != 0:
            continue
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in ln["spans"]).strip()
            nchar = sum(len(s["text"].strip()) for s in spans)
            size = max(s["size"] for s in spans)
            bold = all(("bold" in s["font"].lower()) or (s["flags"] & 16) for s in spans)
            out.append({"block": b_idx, "bbox": pymupdf.Rect(ln["bbox"]), "text": text,
                        "size": size, "bold": bold, "nchar": nchar})
    return out


def body_font_size(doc: pymupdf.Document, sample: int = 40) -> float:
    """Most common font size (by characters) over a sample of pages."""
    sizes: collections.Counter[float] = collections.Counter()
    step = max(1, doc.page_count // sample)
    for i in range(0, doc.page_count, step):
        for ln in _lines(doc[i]):
            sizes[round(ln["size"] * 2) / 2] += ln["nchar"]
    return sizes.most_common(1)[0][0] if sizes else 10.0


def repeated_margin_lines(doc: pymupdf.Document) -> set[str]:
    """Normalised text of lines repeating in the top/bottom margins on ≥8% of pages.

    Every page is scanned: reports alternate headers on left/right pages, so a
    fixed sampling step can hit only one parity and miss half the headers.
    """
    counts: collections.Counter[str] = collections.Counter()
    n = 0
    for i in range(doc.page_count):
        page = doc[i]
        h = page.rect.height
        seen = set()
        for ln in _lines(page):
            if ln["bbox"].y1 < h * MARGIN or ln["bbox"].y0 > h * (1 - MARGIN):
                seen.add(norm_key(ln["text"]))
        counts.update(seen)
        n += 1
    return {k for k, c in counts.items() if c >= max(3, 0.08 * n) and len(k) < 120}


def _heading_level(ln: dict, body: float) -> int | None:
    text = ln["text"].strip()
    if len(text) < 3 or len(text) > 140 or not re.search(r"[A-Za-z]{3}", text):
        return None
    if _DIGITS.fullmatch(text.replace(" ", "")):
        return None
    if ln["size"] >= body + 6:
        return 1
    if ln["size"] >= body + 2 and len(text) <= 100:
        return 2
    if ln["bold"] and len(text) <= 90 and not text.endswith((".", ",", ";")) and ln["size"] >= body - 0.6:
        return 3
    if ln["bold"] and _NOTE_HEADING.match(text):
        return 3
    return None


def _overlaps(r: pymupdf.Rect, areas: list[pymupdf.Rect]) -> bool:
    return any((r & a).get_area() > 0.5 * (r.get_area() or 1) for a in areas)


def _reading_order(blocks: list[dict], page_width: float) -> list[dict]:
    """Band-based column ordering (see module docstring)."""
    mid = page_width / 2
    blocks = sorted(blocks, key=lambda b: (round(b["bbox"].y0), b["bbox"].x0))
    ordered, band = [], []

    def flush():
        left = [b for b in band if b["bbox"].x0 < mid - 5]
        right = [b for b in band if b["bbox"].x0 >= mid - 5]
        ordered.extend(sorted(left, key=lambda b: b["bbox"].y0))
        ordered.extend(sorted(right, key=lambda b: b["bbox"].y0))
        band.clear()

    for b in blocks:
        full = b["bbox"].width > page_width * 0.6 or b.get("table") is not None
        if full:
            flush()
            ordered.append(b)
        else:
            band.append(b)
    flush()
    return ordered


def page_blocks(page: pymupdf.Page, body: float, boilerplate: set[str],
                table_rects: list[pymupdf.Rect]) -> tuple[list[Block], str | None, str]:
    """Return (blocks in reading order, running header text, title-zone text).

    Tables are NOT included here; the caller inserts table blocks using their
    bbox via `merge_tables_into_order`.
    """
    h = page.rect.height
    header_parts: list[str] = []
    groups: dict[int, list[dict]] = collections.defaultdict(list)
    for ln in _lines(page):
        in_margin = ln["bbox"].y1 < h * MARGIN or ln["bbox"].y0 > h * (1 - MARGIN)
        if in_margin and (norm_key(ln["text"]) in boilerplate or _DIGITS.fullmatch(ln["text"].strip())):
            if ln["bbox"].y1 < h * MARGIN and not _DIGITS.fullmatch(ln["text"].strip()):
                header_parts.append(one_line(ln["text"]))
            continue
        if _overlaps(ln["bbox"], table_rects):
            continue
        groups[ln["block"]].append(ln)

    # split PyMuPDF blocks into heading lines and paragraph runs
    raw: list[dict] = []
    for lines in groups.values():
        para: list[dict] = []

        def flush_para():
            if para:
                r = pymupdf.Rect(para[0]["bbox"])
                for p in para[1:]:
                    r |= p["bbox"]
                raw.append({"type": "paragraph", "bbox": r,
                            "text": clean_text("\n".join(p["text"] for p in para))})
                para.clear()

        for ln in lines:
            lvl = _heading_level(ln, body)
            # a bold line inside a long paragraph block is emphasis, not a heading
            if lvl == 3 and len(lines) > 3 and not _NOTE_HEADING.match(ln["text"].strip()):
                lvl = None
            if lvl:
                flush_para()
                raw.append({"type": "heading", "level": lvl, "bbox": ln["bbox"],
                            "text": clean_text(one_line(ln["text"]))})
            else:
                para.append(ln)
        flush_para()

    # merge consecutive heading lines of the same level (multi-line titles)
    merged: list[dict] = []
    for b in sorted(raw, key=lambda b: (round(b["bbox"].y0), b["bbox"].x0)):
        prev = merged[-1] if merged else None
        if (prev and b["type"] == "heading" and prev["type"] == "heading" and prev["level"] == b["level"]
                and 0 <= b["bbox"].y0 - prev["bbox"].y1 < 8 and abs(b["bbox"].x0 - prev["bbox"].x0) < 40):
            prev["text"] += " " + b["text"]
            prev["bbox"] |= b["bbox"]
        else:
            merged.append(b)

    ordered = _reading_order(merged, page.rect.width)
    title_zone = " ".join(b["text"] for b in ordered[:6] if b["bbox"].y0 < h * 0.35)
    blocks = [Block(type=b["type"], text=b["text"], level=b.get("level"),
                    bbox=[round(v, 1) for v in b["bbox"]]) for b in ordered if b["text"]]
    running = " · ".join(dict.fromkeys(header_parts)) or None
    return blocks, running, title_zone


def insert_tables(blocks: list[Block], tables: list[Block]) -> list[Block]:
    """Place table blocks into the text flow by vertical position."""
    out = list(blocks)
    for tb in sorted(tables, key=lambda t: t.bbox[1]):
        idx = len(out)
        for i, b in enumerate(out):
            if b.bbox and b.bbox[1] > tb.bbox[1] and (b.bbox[2] - b.bbox[0]) and not (
                    b.bbox[0] > tb.bbox[2] or b.bbox[2] < tb.bbox[0]):
                idx = i
                break
        out.insert(idx, tb)
    return out
