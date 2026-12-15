"""Table detection, clean-up and cross-page merging.

Detector: PyMuPDF `page.find_tables()` with the default *lines* strategy.
On the AGEL balance sheet it reproduces the statement exactly (67 rows × 4
cols), while the *text* strategy shreds words across columns. Cost is about
0.2 s/page, so it only runs on pages that look tabular (vector drawings or
many numbers), which skips most narrative pages.

Every table is turned into a TableData with clean cells, a header row, the
unit, a caption and statement tags, plus Markdown for the LLM.
"""
from __future__ import annotations

import re

import pymupdf

from ingest.models import StatementType, TableData
from ingest.textnorm import fix_rupee, is_number_cell, one_line

MIN_DRAWINGS = 20          # ruled tables draw many line segments
MIN_NUMERIC_WORDS = 25     # …or the page is number-dense
_NUM_WORD = re.compile(r"^\(?-?[\d,]+(?:\.\d+)?\)?$")

STATEMENT_PATTERNS: list[tuple[StatementType, re.Pattern]] = [
    ("balance_sheet", re.compile(r"balance\s+sheet|statement\s+of\s+(?:consolidated\s+|standalone\s+)?(?:financial\s+position|assets\s+and\s+liabilities)", re.I)),
    ("income_statement", re.compile(r"statement\s+of\s+(?:consolidated\s+|standalone\s+)?profit\s+(?:and|&|or)\s+loss|profit\s+(?:and|&)\s+loss\s+account|income\s+statement|statement\s+of\s+(?:comprehensive\s+)?income|statement\s+of\s+(?:audited\s+)?(?:consolidated\s+|standalone\s+)?financial\s+results|(?:audited|unaudited)\s+(?:consolidated\s+|standalone\s+)?financial\s+results\s+for\s+the\s+(?:quarter|year|half)", re.I)),
    ("cash_flow", re.compile(r"cash\s+flows?\s+statement|statement\s+of\s+(?:consolidated\s+|standalone\s+)?cash\s+flows?", re.I)),
    ("equity_changes", re.compile(r"statement\s+of\s+(?:consolidated\s+|standalone\s+)?changes\s+in\s+(?:shareholders['’]?\s+)?equity", re.I)),
]


def detect_statement(title_text: str, strict: bool = False) -> StatementType | None:
    """Statement type from a page's title zone (headings / first lines).

    strict=True (used for a single heading): the statement name must open the
    heading, so sentences that merely mention "…in the Statement of Profit and
    Loss" are not treated as statement titles.
    """
    if re.search(r"notes\s+to|notes\s+forming", title_text, re.I):
        return None  # notes pages mention statements but are not the statement
    for kind, pat in STATEMENT_PATTERNS:
        m = pat.search(title_text)
        if m and (not strict or (m.start() <= 25 and len(title_text) <= 100)):
            return kind
    return None


def detect_consolidated(text: str) -> bool | None:
    t = text.lower()
    if "consolidated" in t:
        return True
    if "standalone" in t or "stand-alone" in t:
        return False
    return None


def looks_tabular(page: pymupdf.Page) -> bool:
    """Cheap gate before the (slower) table detector."""
    if len(page.get_drawings()) >= MIN_DRAWINGS:
        return True
    nums = sum(1 for w in page.get_text("words") if _NUM_WORD.match(w[4]) and any(c.isdigit() for c in w[4]))
    return nums >= MIN_NUMERIC_WORDS


def _clean_cell(c: str | None) -> str:
    return fix_rupee(one_line(c or ""))


def _clean_grid(raw: list[list[str | None]]) -> list[list[str]]:
    grid = []
    for row in raw:
        cells = [_clean_cell(c) for c in row]
        # merged label cells are repeated by the detector → keep only the first copy.
        # NEVER de-duplicate numbers: equal values in adjacent year columns are real
        # (e.g. Goodwill 3 | 3).
        for i in range(len(cells) - 1, 0, -1):
            if cells[i] and cells[i] == cells[i - 1] and not is_number_cell(cells[i]):
                cells[i] = ""
        grid.append(cells)
    grid = [r for r in grid if any(r)]
    if not grid:
        return grid
    ncols = max(len(r) for r in grid)
    grid = [r + [""] * (ncols - len(r)) for r in grid]
    keep = [j for j in range(ncols) if any(r[j] for r in grid)]
    return [[r[j] for j in keep] for r in grid]


def _md_escape(s: str) -> str:
    return s.replace("|", "\\|")


def to_markdown(headers: list[str], rows: list[list[str]], caption: str | None = None, unit: str | None = None) -> str:
    lines = []
    if caption:
        lines.append(f"**{caption}**" + (f" (amounts in {unit})" if unit else ""))
    elif unit:
        lines.append(f"(amounts in {unit})")
    ncols = len(headers) if headers else (len(rows[0]) if rows else 0)
    head = headers or [""] * ncols
    lines.append("| " + " | ".join(_md_escape(h) for h in head) + " |")
    lines.append("|" + "---|" * ncols)
    for r in rows:
        lines.append("| " + " | ".join(_md_escape(c) for c in r) + " |")
    return "\n".join(lines)


def _numeric_ratio(rows: list[list[str]]) -> float:
    cells = [c for r in rows for c in r[1:] if c]
    return (sum(is_number_cell(c) for c in cells) / len(cells)) if cells else 0.0


def extract_tables(page: pymupdf.Page) -> list[TableData]:
    """Detect and clean all tables on a page (page-level tags added by caller)."""
    if not looks_tabular(page):
        return []
    try:
        found = page.find_tables()
    except Exception:  # noqa: BLE001 — malformed page content; skip tables, keep text
        return []
    page_area = page.rect.get_area() or 1.0
    out: list[TableData] = []
    for t in found.tables:
        grid = _clean_grid(t.extract())
        if len(grid) < 2 or len(grid[0]) < 2:
            continue
        if t.header.external and any(t.header.names):
            headers = [_clean_cell(h) for h in t.header.names]
            headers = [h if not re.fullmatch(r"Col\d+", h) else "" for h in headers]
            if len(headers) != len(grid[0]):
                headers, rows = grid[0], grid[1:]
            else:
                rows = grid
        else:
            headers, rows = grid[0], grid[1:]
        ratio = _numeric_ratio(rows)
        bbox = pymupdf.Rect(t.bbox)
        # reject layout boxes: huge "tables" with almost no numbers
        if ratio < 0.15 and (bbox.get_area() / page_area > 0.6 or len(grid[0]) < 3):
            continue
        out.append(TableData(
            headers=headers, rows=rows, page_start=page.number + 1, page_end=page.number + 1,
            bbox=[round(v, 1) for v in bbox], numeric_ratio=round(ratio, 3),
        ))
    return out


def _row_is_header_like(row: list[str]) -> bool:
    filled = [c for c in row if c]
    return bool(filled) and not any(is_number_cell(c) for c in filled[1:])


def can_continue(prev: TableData, nxt: TableData) -> bool:
    """Does `nxt` (top of the next page) continue `prev` (bottom of this page)?"""
    if nxt.page_start != prev.page_end + 1:
        return False
    if len(nxt.rows[0] if nxt.rows else nxt.headers) != len(prev.rows[0] if prev.rows else prev.headers):
        return False
    same_header = [h.lower() for h in nxt.headers] == [h.lower() for h in prev.headers]
    same_statement = nxt.statement_type is not None and nxt.statement_type == prev.statement_type
    return same_header or same_statement or not _row_is_header_like(nxt.headers)


def merge_into(prev: TableData, nxt: TableData) -> None:
    """Append `nxt` to `prev` in place (dropping a repeated header)."""
    same_header = [h.lower() for h in nxt.headers] == [h.lower() for h in prev.headers]
    prev.rows.extend(nxt.rows if same_header else [nxt.headers, *nxt.rows])
    prev.page_end = nxt.page_end
    prev.numeric_ratio = round(_numeric_ratio(prev.rows), 3)
    prev.markdown = to_markdown(prev.headers, prev.rows, prev.caption, prev.unit)
