"""Per-document extraction: SourceFile → DocExtraction (cached as JSON).

For each PDF page:
  1. signals + classification          (classify.py)
  2. tables (gated) → TableData         (tables.py)
  3. text blocks, headings, header zone (layout.py)
  4. page context: report part, statement type, consolidated/standalone, unit
  5. tables get caption/unit/statement tags and are placed in reading order
Then, per document:
  6. tables that continue onto the next page are merged into one table
Scanned pages keep their existing OCR text layer (if any) as provisional text
and are flagged `needs_ocr` for the vision OCR stage (Task 3). Image files
become a single `image` page flagged `needs_ocr`.
"""
from __future__ import annotations

import logging
import re
import time

import pymupdf

from ingest import classify as cls
from ingest import layout, tables
from ingest.enrich import enrich
from ingest.models import Block, DocExtraction, DocMeta, PageContent, SourceFile
from ingest.textnorm import clean_text, parse_unit

log = logging.getLogger(__name__)
pymupdf.TOOLS.mupdf_display_errors(False)   # collect MuPDF warnings instead of printing them

# Report parts, checked against running headers and top headings; carried forward.
PARTS: list[tuple[str, re.Pattern]] = [
    ("Independent Auditor's Report", re.compile(r"independent\s+auditor", re.I)),
    ("Consolidated Financial Statements", re.compile(r"consolidated\s+(?:financial\s+statements|balance\s+sheet|statement\s+of|cash\s+flow)|notes\s+to\s+(?:the\s+)?consolidated", re.I)),
    ("Standalone Financial Statements", re.compile(r"standalone\s+(?:financial\s+statements|balance\s+sheet|statement\s+of|cash\s+flow)|notes\s+to\s+(?:the\s+)?standalone|notes\s+(?:to|forming\s+part\s+of)\s+(?:the\s+)?financial\s+statements", re.I)),
    ("Financial Results", re.compile(r"(?:audited|unaudited)\s+(?:standalone\s+|consolidated\s+)?financial\s+results", re.I)),
    ("Directors' Report", re.compile(r"directors['’]?\s+report|board['’]?s\s+report", re.I)),
    ("Management Discussion and Analysis", re.compile(r"management\s+discussion", re.I)),
    ("Corporate Governance Report", re.compile(r"corporate\s+governance", re.I)),
    ("Business Responsibility and Sustainability Report", re.compile(r"business\s+responsibility", re.I)),
    ("Notice of AGM", re.compile(r"^notice\b|notice\s+of\s+(?:the\s+)?annual\s+general", re.I)),
]


def _detect_part(texts: list[str]) -> str | None:
    for t in texts:
        for name, pat in PARTS:
            if t and pat.search(t):
                return name
    return None


def _unit_from_page(page_text: str) -> str | None:
    for line in page_text.splitlines():
        if len(line) < 120 and (u := parse_unit(line)):
            return u
    return None


def _nearest_heading(tb_bbox: list[float], blocks: list[Block]) -> str | None:
    """Lowest heading above the table that overlaps it horizontally.

    Horizontal overlap matters for two-page spreads (AGEL FY20: Balance Sheet on
    the left half, Statement of Profit and Loss on the right half of one page).
    """
    x0, y0, x1, _ = tb_bbox
    best, best_y = None, -1.0
    for b in blocks:
        if b.type != "heading" or not b.bbox:
            continue
        bx0, _, bx1, by1 = b.bbox
        if by1 <= y0 + 2 and bx1 > x0 and bx0 < x1 and by1 > best_y:
            best, best_y = b.text, by1
    return best


def _caption_for(tb_bbox: list[float], blocks: list[Block], fallback: str | None) -> str | None:
    """Closest heading above the table, prefixed by the page title when different."""
    best = _nearest_heading(tb_bbox, blocks)
    if best and tables.detect_statement(best, strict=True):
        return best                          # a statement title is a complete caption
    if best and fallback and fallback.lower() not in best.lower() and best.lower() not in fallback.lower():
        return f"{fallback} — {best}"       # e.g. "Consolidated Balance Sheet — as at March 31, 2024"
    return best or fallback


def extract_pdf(src: SourceFile) -> DocExtraction:
    t0 = time.time()
    doc = pymupdf.open(src.path)
    errors: list[str] = []
    first_text = "\n".join(doc[i].get_text() for i in range(min(5, doc.page_count)))
    meta = enrich(src.file_name, first_text, doc.page_count)
    body = layout.body_font_size(doc)
    boiler = layout.repeated_margin_lines(doc)

    pages: list[PageContent] = []
    part: str | None = None
    part_unit: str | None = None
    for page in doc:
        pno = page.number + 1
        try:
            sig = cls.page_signals(page)
            kind = cls.classify(sig)
            pc = PageContent(
                page_number=pno, page_label=page.get_label() or None, kind=kind,
                char_count=sig.visible_chars, image_coverage=round(sig.max_image_cov, 3),
                images=sig.images if kind in ("mixed", "scanned") else [],
                needs_ocr=kind == "scanned",
            )
            if kind == "blank":
                pages.append(pc)
                continue

            page_text = page.get_text()
            if kind == "scanned":
                # provisional: the scanner's own OCR layer (low quality); replaced in Task 3
                txt = clean_text(page_text)
                if txt:
                    pc.blocks = [Block(type="paragraph", text=txt)]
                    pc.warnings.append("provisional_ocr_layer_text")
                title_zone, running = txt[:300], None
                table_list: list = []
            else:
                table_list = tables.extract_tables(page)
                rects = [pymupdf.Rect(t.bbox) for t in table_list]
                blocks, running, title_zone = layout.page_blocks(page, body, boiler, rects)
                pc.blocks = blocks
            pc.running_header = running

            # ---- page context -------------------------------------------------
            top_heads = [b.text for b in pc.blocks if b.type == "heading" and (b.level or 9) <= 2][:3]
            new_part = _detect_part([running or "", *top_heads, title_zone])
            if new_part and new_part != part:
                part, part_unit = new_part, None
            pc.part = part
            unit = _unit_from_page(page_text)
            if unit:
                part_unit = unit
            elif part and ("Financial" in part):
                unit = part_unit            # notes pages inherit the statements' unit
            pc.unit = unit
            statement = tables.detect_statement(" ".join([running or "", title_zone, *top_heads]))
            consolidated = tables.detect_consolidated(" ".join([running or "", title_zone, part or ""]))
            if statement and consolidated is None:
                # older reports title standalone statements just "Balance Sheet"
                consolidated = False
                part = pc.part = "Standalone Financial Statements"
            if consolidated is None and part == "Standalone Financial Statements":
                consolidated = False

            # ---- tables -----------------------------------------------------
            page_title = top_heads[0] if top_heads else (running or None)
            tblocks = []
            for t in table_list:
                t.caption = _caption_for(t.bbox, pc.blocks, page_title)
                t.unit = unit
                # several statements can share one page (AGEL FY20: Balance Sheet +
                # Statement of Profit and Loss) → the table's own heading wins
                # order: table's own heading → its caption (page-half title) → page title zone
                own = tables.detect_statement(_nearest_heading(t.bbox, pc.blocks) or "", strict=True)
                t.statement_type = own or tables.detect_statement(t.caption or "") or statement
                t.is_consolidated = consolidated
                t.markdown = tables.to_markdown(t.headers, t.rows, t.caption, t.unit)
                tblocks.append(Block(type="table", text=t.caption or "", bbox=t.bbox, table=t))
            if tblocks:
                pc.blocks = layout.insert_tables(pc.blocks, tblocks)
            pages.append(pc)
        except Exception as e:  # noqa: BLE001 — one bad page must not kill the document
            errors.append(f"page {pno}: {type(e).__name__}: {e}")
            pages.append(PageContent(page_number=pno, kind="blank", warnings=[f"error: {e}"]))

    merged = _merge_cross_page_tables(pages)
    warnings = pymupdf.TOOLS.mupdf_warnings()
    if warnings:
        errors.append(f"mupdf warnings: {warnings[:300]}")
    ex = DocExtraction(source=src, meta=meta, pages=pages, seconds=round(time.time() - t0, 1), errors=errors)
    log.info("%s: %d pages, %d tables merged across pages", src.file_name, len(pages), merged)
    return ex


def _title_key(text: str) -> str:
    t = re.sub(r"\((?:contd|cont'd|continued)\.?\)|\b(?:contd|continued)\b\.?", "", text, flags=re.I)
    return re.sub(r"[^a-z]", "", t.lower().replace("flows", "flow"))


def _merge_cross_page_tables(pages: list[PageContent]) -> int:
    """Merge a table ending page N into a table starting page N+1."""
    merged = 0
    for i in range(len(pages) - 1):
        cur, nxt = pages[i], pages[i + 1]
        if not cur.blocks or not nxt.blocks:
            continue
        last = cur.blocks[-1]
        # the continuing table must be the first content of the next page
        # (a repeated title heading identical to this page's is allowed)
        # skip leading headings/short lines that repeat this page's titles
        # ("Statement of Cash Flow (Contd.)", "for the year ended …", company name)
        j = 0
        cur_titles = {_title_key(b.text) for b in cur.blocks if b.type in ("heading", "paragraph") and len(b.text) < 120}
        while j < len(nxt.blocks) and nxt.blocks[j].type != "table" and len(nxt.blocks[j].text) < 120 \
                and _title_key(nxt.blocks[j].text) in cur_titles:
            j += 1
        if j >= len(nxt.blocks):
            continue
        first = nxt.blocks[j]
        if last.type == "table" and first.type == "table" and last.table and first.table \
                and tables.can_continue(last.table, first.table):
            tables.merge_into(last.table, first.table)
            # keep a pointer in the next page's flow so its text stays readable
            nxt.blocks[j] = Block(type="paragraph", text=f"[continuation of table '{last.table.caption}' from page {last.table.page_start}]")
            merged += 1
    return merged


def extract_image(src: SourceFile) -> DocExtraction:
    """PNG/JPEG: one page, OCR happens in Task 3."""
    meta = enrich(src.file_name, "", 1)
    meta.doc_kind = meta.doc_kind if meta.doc_kind != "financial_document" else "statement_image"
    page = PageContent(page_number=1, kind="image", needs_ocr=True)
    return DocExtraction(source=src, meta=meta, pages=[page])


def extract(src: SourceFile) -> DocExtraction:
    if src.mime_type == "application/pdf":
        return extract_pdf(src)
    return extract_image(src)


__all__ = ["extract", "DocExtraction", "DocMeta"]
