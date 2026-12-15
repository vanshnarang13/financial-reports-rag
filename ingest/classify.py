"""Per-page classification: text / scanned / mixed / blank.

Classification is done per PAGE, not per file, because real reports mix both:
`agel_Q4-FY25.pdf` has 15 native pages and 35 scanned pages (audited results)
that carry an *invisible* OCR text layer added by the scanner software.

Signals (all cheap, no rendering needed):
* visible_chars    – characters drawn normally
* invisible_ratio  – share of characters drawn with render mode 3 (invisible),
                     the signature of a scanner's OCR layer
* max_image_cov    – largest single image's share of the page area
* informative images – images big enough to hold a chart/table (for Task 3)

Rules (thresholds tuned on the dataset, see README):
* blank   : < 20 visible chars and no meaningful image
* scanned : invisible OCR layer over a full-page image, OR almost no text
            (< 200 chars) on a page dominated by an image
* mixed   : real text plus at least one large, non-background image
* text    : everything else
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pymupdf

from ingest.models import ImageRef, PageKind

FULL_PAGE_IMG = 0.85      # image covering ≥85% of the page = scan or background
SCANNED_MIN_IMG = 0.50    # low-text page dominated by an image → treat as scan
LOW_TEXT_CHARS = 200
BLANK_CHARS = 20
INFORMATIVE_IMG_COV = 0.12  # candidate chart/table images (Task 3 vision decides)
MIN_IMG_PX = 150


@dataclass
class PageSignals:
    visible_chars: int
    invisible_ratio: float
    max_image_cov: float
    images: list[ImageRef] = field(default_factory=list)


def page_signals(page: pymupdf.Page) -> PageSignals:
    total = invisible = 0
    for span in page.get_texttrace():
        n = sum(1 for c in span["chars"] if chr(c[0]).strip())
        total += n
        if span["type"] == 3 or span.get("opacity", 1) == 0:
            invisible += n
    page_area = page.rect.get_area() or 1.0
    images: list[ImageRef] = []
    max_cov = 0.0
    for info in page.get_image_info(xrefs=True):
        r = pymupdf.Rect(info["bbox"]) & page.rect
        cov = r.get_area() / page_area
        max_cov = max(max_cov, cov)
        if cov >= INFORMATIVE_IMG_COV and min(info["width"], info["height"]) >= MIN_IMG_PX:
            images.append(ImageRef(
                xref=info.get("xref", 0), bbox=[round(v, 1) for v in r],
                width=info["width"], height=info["height"], coverage=round(min(cov, 1.0), 3),
            ))
    return PageSignals(
        visible_chars=total - invisible,
        invisible_ratio=(invisible / total) if total else 0.0,
        max_image_cov=min(max_cov, 1.0),
        images=images,
    )


def classify(sig: PageSignals) -> PageKind:
    if sig.invisible_ratio > 0.5 and sig.max_image_cov >= FULL_PAGE_IMG:
        return "scanned"                      # scanner OCR layer over a page image
    if sig.visible_chars < LOW_TEXT_CHARS and sig.max_image_cov >= SCANNED_MIN_IMG:
        return "scanned"                      # image-only page (no usable text layer)
    if sig.visible_chars < BLANK_CHARS and not sig.images:
        return "blank"
    # a large image that is NOT a full-page background behind real text
    if any(img.coverage < FULL_PAGE_IMG for img in sig.images) and sig.visible_chars >= LOW_TEXT_CHARS:
        return "mixed"
    return "text"
