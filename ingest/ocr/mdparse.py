"""Convert vision-OCR markdown into the same Block/TableData structures that
native text extraction produces, so OCR'd pages flow through chunking,
description and retrieval exactly like text pages (incl. table-aware chunks).
"""
from __future__ import annotations

import re

from ingest import tables
from ingest.models import Block, TableData
from ingest.textnorm import clean_text, fix_rupee, is_number_cell

_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def _cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    parts = re.split(r"(?<!\\)\|", line)
    return [fix_rupee(p.replace("\\|", "|").strip()) for p in parts]


def _numeric_ratio(rows: list[list[str]]) -> float:
    cells = [c for r in rows for c in r[1:] if c]
    return (sum(is_number_cell(c) for c in cells) / len(cells)) if cells else 0.0


def markdown_to_blocks(md: str, page_number: int, unit: str | None,
                       default_caption: str | None) -> list[Block]:
    """Split OCR markdown into heading / paragraph / table blocks."""
    blocks: list[Block] = []
    lines = md.splitlines()
    i, para = 0, []
    last_heading = default_caption

    def flush_para():
        text = clean_text("\n".join(para))
        if text:
            blocks.append(Block(type="paragraph", text=text))
        para.clear()

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("|"):
            flush_para()
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            rows = [_cells(l) for l in tbl_lines if not _SEP.match(l.strip())]
            if len(rows) >= 2:
                ncols = max(len(r) for r in rows)
                rows = [r + [""] * (ncols - len(r)) for r in rows]
                headers, body = rows[0], rows[1:]
                caption = last_heading
                t = TableData(
                    caption=caption, unit=unit, headers=headers, rows=body,
                    page_start=page_number, page_end=page_number,
                    numeric_ratio=round(_numeric_ratio(body), 3),
                    statement_type=tables.detect_statement(caption or ""),
                )
                t.markdown = tables.to_markdown(t.headers, t.rows, t.caption, t.unit)
                blocks.append(Block(type="table", text=caption or "", table=t))
            continue
        if m := _HEADING.match(line.strip()):
            flush_para()
            text = clean_text(m.group(2))
            if text:
                blocks.append(Block(type="heading", level=min(len(m.group(1)), 3), text=text))
                last_heading = text
        elif line.strip():
            para.append(line)
        else:
            flush_para()
        i += 1
    flush_para()
    return blocks
