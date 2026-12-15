"""Typed data contracts between ingestion stages.

    loader  → SourceFile
    extract → DocExtraction(meta: DocMeta, pages: [PageContent(blocks: [Block])])
    chunk   → parents + children  (Task 4)

Keeping these as pydantic models lets every stage be run/tested in isolation
and lets extraction results be cached as JSON (`.cache/extract/<file>.json`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PageKind = Literal["text", "scanned", "mixed", "blank", "image"]
"""text    – real text layer, extract directly
scanned – (almost) no text layer but large images → full-page OCR
mixed   – text layer + a large embedded image (chart/scanned table) → text + image OCR
blank   – nothing useful (separator / intentionally blank page) → skipped
image   – a standalone PNG/JPEG file → OCR"""

BlockType = Literal["heading", "paragraph", "table", "image"]
StatementType = Literal["balance_sheet", "income_statement", "cash_flow", "equity_changes"]


class SourceFile(BaseModel):
    path: Path
    file_name: str
    sha256: str
    mime_type: str  # application/pdf | image/png | image/jpeg
    size_bytes: int


class DocMeta(BaseModel):
    company: str | None = None          # 'Adani Green Energy Limited'
    company_slug: str | None = None     # 'agel'
    fiscal_year: str | None = None      # 'FY24'
    period: str | None = None           # 'FY' | 'Q4'
    doc_kind: str | None = None         # annual_report | investor_presentation | financial_statement
    page_count: int = 0


class TableData(BaseModel):
    caption: str | None = None
    unit: str | None = None             # '₹ crore'
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    markdown: str = ""
    page_start: int
    page_end: int
    bbox: list[float] | None = None     # on page_start
    statement_type: StatementType | None = None
    is_consolidated: bool | None = None
    numeric_ratio: float = 0.0          # share of data cells that are numbers (quality signal)


class VisualData(BaseModel):
    """Vision-model output for an image region or a scanned page (Task 3)."""
    kind: str = "text"                  # financial_statement | table | chart | infographic | photo | ...
    title: str = ""
    description: str = ""
    key_facts: list[str] = Field(default_factory=list)
    periods: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    is_informative: bool = True
    markdown: str = ""                  # verbatim OCR transcription
    unit: str | None = None
    engine: str = "openai-vision"       # openai-vision | tesseract
    model: str | None = None
    confidence: float | None = None     # tesseract mean word confidence
    storage_url: str | None = None      # rendered image in Supabase Storage
    bbox: list[float] | None = None


class Block(BaseModel):
    type: BlockType
    text: str = ""                      # heading/paragraph text; table: caption
    level: int | None = None            # heading level (1 = biggest)
    bbox: list[float] | None = None
    table: TableData | None = None
    image: VisualData | None = None     # type == "image": chart / infographic / picture of a table


class ImageRef(BaseModel):
    """A large embedded image worth OCR/describing in Task 3."""
    xref: int
    bbox: list[float]
    width: int
    height: int
    coverage: float                     # share of the page area


class PageContent(BaseModel):
    page_number: int                    # 1-based physical page (matches #page=N in viewers)
    page_label: str | None = None       # printed page number, if the PDF defines labels
    kind: PageKind
    char_count: int = 0
    image_coverage: float = 0.0
    part: str | None = None             # report part, e.g. 'Consolidated Financial Statements'
    running_header: str | None = None
    unit: str | None = None             # page-level unit statement ('₹ crore')
    blocks: list[Block] = Field(default_factory=list)
    images: list[ImageRef] = Field(default_factory=list)
    needs_ocr: bool = False             # scanned page or image → Task 3
    ocr_engine: str | None = None       # set once OCR has run: openai-vision | tesseract
    ocr_confidence: float | None = None
    page_visual: VisualData | None = None  # whole-page vision result (scanned pages / image files)
    storage_url: str | None = None      # page render in Supabase Storage
    warnings: list[str] = Field(default_factory=list)


class DocExtraction(BaseModel):
    source: SourceFile
    meta: DocMeta
    pages: list[PageContent]
    seconds: float = 0.0
    errors: list[str] = Field(default_factory=list)
