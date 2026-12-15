"""Document-level metadata: company, fiscal year, period, document kind.

Two independent signals are combined:
1. the file name  (e.g. agel_FY24.pdf → slug 'agel', FY24; agel_Q4-FY25 → Q4)
2. the document text (company name ending in Limited/PLC/Inc…, "2023-24",
   "Annual Report", "results for the quarter")
so that new / differently named files (e.g. a
reviewer's own file) still get sensible metadata.
"""
from __future__ import annotations

import collections
import re

from ingest.models import DocMeta

# Canonical names for the slugs used in this dataset (file names use 'waree'
# while the company is 'Waaree'). Text detection is still used as a fallback.
KNOWN_COMPANIES = {
    "agel": "Adani Green Energy Limited",
    "renew": "ReNew Energy Global PLC",
    "waree": "Waaree Energies Limited",
    "waaree": "Waaree Energies Limited",
}

_COMPANY_RE = re.compile(
    r"\b([A-Z][A-Za-z&.\-]*(?:\s+[A-Z][A-Za-z&.\-]*){0,5}\s+"
    r"(?:Limited|Ltd\.?|PLC|Plc|Inc\.?|Incorporated|Corporation|Corp\.?|LLC|Group))\b"
)
_FY_FILE_RE = re.compile(r"FY[-_ ]?(\d{2,4})", re.I)
_Q_FILE_RE = re.compile(r"(?<![A-Za-z])Q([1-4])(?![0-9])", re.I)
_FY_TEXT_RE = re.compile(r"\b(?:FY\s?)?20(\d{2})\s?[-–/]\s?(?:20)?(\d{2})\b")
_YEAR_FILE_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_Q_TEXT_RE = re.compile(r"\b(?:Q([1-4])\s+20\d{2}|(first|second|third|fourth)\s+quarter)\b", re.I)
_ORDINAL_Q = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
_YEAR_END_RE = re.compile(r"(?:March|December|June|September)\s+3[01],?\s+20(\d{2})", re.I)


def _fy_from_short(yy: str) -> str:
    return f"FY{yy[-2:]}"


def _detect_company(text: str) -> str | None:
    counts = collections.Counter(m.group(1).strip() for m in _COMPANY_RE.finditer(text))
    # ignore auditors / generic words
    for bad in ("Chartered Accountants", "LLP"):
        for k in list(counts):
            if bad in k:
                del counts[k]
    if not counts:
        return None
    name = counts.most_common(1)[0][0]
    return name.title() if name.isupper() else name


_SUFFIX_RE = re.compile(r"\b(limited|ltd\.?|plc|inc\.?|incorporated|llc)$", re.I)


def _slugify(name: str) -> str:
    base = _SUFFIX_RE.sub("", name.strip()).strip(" .,")
    return re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-") or "unknown"


def enrich(file_name: str, first_pages_text: str, page_count: int) -> DocMeta:
    stem = file_name.rsplit(".", 1)[0]
    first_token = re.split(r"[_\-\s]", stem)[0].lower() or None

    if first_token in KNOWN_COMPANIES:
        slug, company = first_token, KNOWN_COMPANIES[first_token]
    else:
        company = _detect_company(first_pages_text)
        # slug from the detected company name ('Company X Ltd.' → 'company-x');
        # the first file-name token is only a fallback ('company_x_…' would give 'company')
        slug = _slugify(company) if company else first_token

    fiscal_year = None
    if m := _FY_FILE_RE.search(stem):
        fiscal_year = _fy_from_short(m.group(1))
    elif m := _FY_TEXT_RE.search(first_pages_text):
        fiscal_year = _fy_from_short(m.group(2))          # '2023-24' → FY24
    elif m := _YEAR_END_RE.search(first_pages_text):
        fiscal_year = _fy_from_short(m.group(1))
    elif m := _YEAR_FILE_RE.search(stem):
        fiscal_year = _fy_from_short(m.group(1))         # 'innovate_inc_…_2023' → FY23

    if m := _Q_FILE_RE.search(stem):
        period = f"Q{m.group(1)}"
    elif m := _Q_TEXT_RE.search(first_pages_text[:3000]):
        period = f"Q{m.group(1) or _ORDINAL_Q[m.group(2).lower()]}"
    else:
        period = "FY"

    low = first_pages_text.lower()
    if period != "FY" or "quarter ended" in low or "financial results" in low:
        doc_kind = "quarterly_results"
    elif "annual report" in low or page_count > 80:
        doc_kind = "annual_report"
    elif any(k in low for k in ("balance sheet", "profit and loss", "cash flow", "income statement")):
        doc_kind = "financial_statement"
    else:
        doc_kind = "financial_document"

    return DocMeta(
        company=company, company_slug=slug, fiscal_year=fiscal_year,
        period=period, doc_kind=doc_kind, page_count=page_count,
    )
