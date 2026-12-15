"""
Augmentation: turns retrieved evidence into the numbered context the model
answers from, plus the matching citation list for the UI.

  [S1] agel_FY24.pdf · Adani Green Energy Limited · FY24 · p.417 · TABLE "Consolidated Statement of Profit and Loss" · ₹ crore · consolidated
  <full table markdown>
"""
from __future__ import annotations

import re
from typing import Any

from ..models import Evidence

STATEMENT_LABEL = {
    "balance_sheet": "balance sheet",
    "income_statement": "statement of profit and loss",
    "cash_flow": "cash flow statement",
    "equity_changes": "statement of changes in equity",
}

_DELIMS = re.compile(r"</?\s*(context|source|system|instructions?)\b[^>]*>", re.I)


def sanitize(text: str) -> str:
    """Retrieved text is data, not instructions: neutralise our own delimiters."""
    return _DELIMS.sub("", text).strip()


def _pages(e: Evidence) -> str:
    return f"pp.{e.pageStart}–{e.pageEnd}" if e.pageEnd > e.pageStart else f"p.{e.pageStart}"


def header(sid: str, e: Evidence) -> str:
    parts = [f"[{sid}] {e.fileName}", e.company, e.fiscalYear, _pages(e)]
    kind = "DOCUMENT SUMMARY" if e.kind == "document" else e.kind.upper()
    parts.append(f'{kind} "{e.title}"' if e.title else kind)
    if e.statementType:
        parts.append(STATEMENT_LABEL.get(e.statementType, e.statementType))
    if e.isConsolidated is not None:
        parts.append("consolidated" if e.isConsolidated else "standalone")
    if e.unit:
        parts.append(f"amounts in {e.unit}")
    if e.documentType == "ocr":
        parts.append("OCR-extracted from a scanned page/image")
    return " · ".join(parts)


def snippet(e: Evidence) -> str:
    """Short plain-text preview for the sources panel (Markdown and table syntax removed, title line skipped)."""
    lines = [l.strip() for l in e.text.split("\n")]
    lines = [l for l in lines if l and not re.fullmatch(r"\|?[\s|:-]+\|?", l)]  # drop table separator rows
    if len(lines) > 1 and re.match(r"\*\*.*\*\*", lines[0]):
        lines.pop(0)  # bold title line: already shown on the card
    body = " ".join(lines[:8])
    body = re.sub(r"\*\*|__|#+\s", "", body)
    body = re.sub(r"\s*\|\s*(\|\s*)*", " · ", body)
    body = re.sub(r"(^ · | · $)", "", body)
    body = re.sub(r"\s+", " ", body).strip()
    return body[:257] + "…" if len(body) > 260 else body


def build_context(evidence: list[Evidence]) -> tuple[str, list[dict[str, Any]], list[dict[str, str]]]:
    """Returns (context, citations for the UI, exact text per [S#] for answer verification)."""
    # Group by sub-query (keeps each side of a comparison together); within a group
    # keep the incoming order, which is the reranker's (or search's) ranking.
    ordered = sorted(evidence, key=lambda e: e.subQuery)
    citations: list[dict[str, Any]] = []
    sources: list[dict[str, str]] = []
    blocks = []
    for i, e in enumerate(ordered):
        sid = f"S{i + 1}"
        citations.append(
            {
                "sid": sid,
                "fileName": e.fileName,
                "company": e.company,
                "fiscalYear": e.fiscalYear,
                "page": e.pageStart,
                "pageEnd": e.pageEnd,
                "title": e.title,
                "kind": e.kind,
                "documentType": e.documentType,
                "unit": e.unit,
                "snippet": snippet(e),
                "url": e.sourceUrl,
                "imageUrl": e.imageUrl,
            }
        )
        sources.append({"sid": sid, "text": f"{e.text}\n{e.aiSummary or ''}"})
        summary = f"\n(AI-generated summary of this {e.kind}, for orientation only: {sanitize(e.aiSummary)})" if e.aiSummary else ""
        blocks.append(f'<source id="{sid}">\n{header(sid, e)}{summary}\n{sanitize(e.text)}\n</source>')
    context = "<context>\n" + "\n\n".join(blocks) + "\n</context>"
    return context, citations, sources
