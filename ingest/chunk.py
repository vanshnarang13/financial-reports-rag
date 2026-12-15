"""Parent-child, section- and table-aware chunking.

PARENTS (never embedded; sent whole to the LLM after a child matches)
  section  – text under one heading path, ≤ ~1,800 tokens (long sections are
             cut into windows at paragraph boundaries); report-part changes
             always start a new section
  table    – one whole table (cross-page tables already merged in Task 2)
  image    – an informative chart / infographic / visual (Task 3 output)
  document – one per file: what the document is (metadata questions)

CHILDREN (embedded + full-text indexed; each starts with a context header
          "company · FY · kind · file p.N · part · heading path")
  text              – ~300-token paragraph groups of a section, small overlap
  table_rows        – ~12 rows with caption, unit and column headers repeated
  table_description – GPT or template description (filled in by describe.py)
  image_description – vision title + description + key facts
  image_ocr         – OCR text of a visual, only if NOT already in the page's
                      text layer (designed text panels would duplicate it)
  doc_summary       – document overview (filled in by describe.py)

A section that contains a table carries a placeholder line instead of the
grid, so table numbers live in exactly one parent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import tiktoken

from ingest.models import Block, DocExtraction, PageContent, TableData
from ingest.tables import to_markdown

ENC = tiktoken.get_encoding("cl100k_base")   # tokenizer of text-embedding-3-*
SECTION_MAX_TOKENS = 1800
CHILD_TOKENS = 300
CHILD_OVERLAP_TOKENS = 40
ROWS_PER_CHILD = 12
MIN_SECTION_TOKENS = 120        # tiny sections are merged into the next one


def ntok(text: str) -> int:
    return len(ENC.encode(text, disallowed_special=()))


@dataclass
class Child:
    content: str                    # header + body (what gets embedded)
    content_type: str
    page_start: int
    page_end: int
    document_type: str              # text | ocr
    embedding: list[float] | None = None

    @property
    def token_count(self) -> int:
        return ntok(self.content)


@dataclass
class Parent:
    kind: str                       # section | table | image | document
    page_start: int
    page_end: int
    content: str
    heading_path: list[str] = field(default_factory=list)
    title: str | None = None
    part: str | None = None
    document_type: str = "text"
    table: TableData | None = None
    image: dict | None = None       # VisualData as dict
    storage_url: str | None = None
    children: list[Child] = field(default_factory=list)
    # tags used for retrieval filters
    unit: str | None = None
    statement_type: str | None = None
    is_consolidated: bool | None = None
    description: dict | None = None  # table/image description payload (describe.py)


# ----------------------------------------------------------------- helpers --
_NAV_SEP = re.compile(r"\s+·\s+")


def clean_caption(caption: str | None) -> str | None:
    """Drop side-navigation tabs that leaked into captions:
    'Strategic Review · Corporate Overview · … — Details of X' → 'Details of X'."""
    if not caption:
        return caption
    parts = [p.strip() for p in caption.split(" — ")]
    parts = [p for p in parts if len(_NAV_SEP.split(p)) < 3]
    out = " — ".join(parts).strip(" :")
    return out or None


def doc_header(ex: DocExtraction) -> str:
    m = ex.meta
    period = f" {m.period}" if m.period and m.period != "FY" else ""
    kind = (m.doc_kind or "document").replace("_", " ")
    return f"{m.company or 'Unknown company'} ({m.company_slug}) · {m.fiscal_year or ''}{period} {kind}"


def ctx_header(ex: DocExtraction, p0: int, p1: int, part: str | None, path: list[str]) -> str:
    pages = f"p.{p0}" if p0 == p1 else f"pp.{p0}-{p1}"
    bits = [doc_header(ex), f"{ex.source.file_name} {pages}"]
    if part:
        bits.append(part)
    if path:
        bits.append(" > ".join(path[-3:]))
    return " · ".join(bits)


def split_tokens(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph boundaries into ~size-token pieces with a small tail overlap."""
    paras = [p for p in re.split(r"\n{1,}", text) if p.strip()]
    out, cur, cur_tok = [], [], 0
    for p in paras:
        t = ntok(p)
        if t > size:                         # very long paragraph → hard split by tokens
            ids = ENC.encode(p, disallowed_special=())
            for i in range(0, len(ids), size - overlap):
                piece = ENC.decode(ids[i:i + size])
                if cur:
                    out.append("\n".join(cur))
                    cur, cur_tok = [], 0
                out.append(piece)
            continue
        if cur and cur_tok + t > size:
            out.append("\n".join(cur))
            tail = ENC.decode(ENC.encode(cur[-1], disallowed_special=())[-overlap:])
            cur, cur_tok = [tail], ntok(tail)
        cur.append(p)
        cur_tok += t
    if cur:
        out.append("\n".join(cur))
    return out


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}|\d[\d,.]*", text.lower()))


def _title_norm(text: str) -> str:
    t = re.sub(r"\((?:contd|cont'd|continued)\.?\)", "", text, flags=re.I)
    return re.sub(r"[^a-z]", "", t.lower())


_PLACEHOLDER = re.compile(r"^\[Table: .*\]$|^## ", re.M)


def substantive_tokens(text: str) -> int:
    """Tokens of real prose (table placeholders and heading lines removed)."""
    return ntok("\n".join(l for l in text.splitlines() if not _PLACEHOLDER.match(l)))


def _doc_type(pc: PageContent) -> str:
    return "ocr" if pc.ocr_engine else "text"


# ------------------------------------------------------------------- main --
def build_parents(ex: DocExtraction) -> list[Parent]:
    parents: list[Parent] = []
    path: list[tuple[int, str]] = []         # heading stack (level, text)
    sec: dict | None = None                   # open section accumulator

    def path_texts() -> list[str]:
        return [t for _, t in path]

    def close_section():
        nonlocal sec
        if sec and sec["text"].strip():
            parents.append(Parent(kind="section", page_start=sec["p0"], page_end=sec["p1"],
                                  content=sec["text"].strip(), heading_path=sec["path"],
                                  title=sec["path"][-1] if sec["path"] else None, part=sec["part"],
                                  document_type=sec["dtype"], unit=sec["unit"]))
        sec = None

    def add_text(pc: PageContent, text: str):
        nonlocal sec
        if sec is None:
            sec = {"p0": pc.page_number, "p1": pc.page_number, "text": "", "path": path_texts(),
                   "part": pc.part, "dtype": _doc_type(pc), "unit": pc.unit}
        if sec["text"] and ntok(sec["text"]) + ntok(text) > SECTION_MAX_TOKENS:
            keep_path = sec["path"]
            close_section()
            sec = {"p0": pc.page_number, "p1": pc.page_number, "text": "", "path": keep_path,
                   "part": pc.part, "dtype": _doc_type(pc), "unit": pc.unit}
        sec["text"] += ("\n" if sec["text"] else "") + text
        sec["p1"] = pc.page_number
        if _doc_type(pc) == "ocr":
            sec["dtype"] = "ocr"
        sec["unit"] = sec["unit"] or pc.unit

    # headings repeated on many pages are page titles ("Notes to Consolidated
    # Financial Statements", "as at and for the year ended …"): the report part
    # already carries that context, so they are neither path nor text
    import collections
    freq = collections.Counter()
    for pc in ex.pages:
        freq.update({_title_norm(b.text) for b in pc.blocks if b.type == "heading"})
    page_titles = {h for h, c in freq.items() if c >= 4}

    for pc in ex.pages:
        if pc.kind == "blank":
            continue
        if sec and pc.part != sec["part"]:
            close_section()                  # report part changed
            path.clear()
        page_text_words = _words(" ".join(b.text for b in pc.blocks if b.type in ("paragraph", "heading")))
        for b in pc.blocks:
            if b.type == "heading":
                if len(_NAV_SEP.split(b.text)) >= 3:
                    continue                 # navigation tab, not a heading
                if _title_norm(b.text) in page_titles:
                    # repeated page title: not added, but still a boundary that
                    # clears stale deeper headings (e.g. "Statement of Cash Flow")
                    lvl = b.level or 3
                    if lvl <= 2:
                        while path and path[-1][0] >= lvl:
                            path.pop()
                    continue
                lvl = b.level or 3
                if sec and ntok(sec["text"]) >= MIN_SECTION_TOKENS:
                    close_section()
                while path and path[-1][0] >= lvl:
                    path.pop()
                path.append((lvl, b.text))
                if sec:                       # small section continues; keep heading inline
                    sec["text"] += f"\n## {b.text}"
                    sec["path"] = path_texts()
            elif b.type == "paragraph":
                if b.text.startswith("[continuation of table"):
                    continue
                add_text(pc, b.text)
            elif b.type == "table" and b.table:
                t = b.table
                t.caption = clean_caption(t.caption) or (path_texts()[-1] if path else None)
                t.markdown = to_markdown(t.headers, t.rows, t.caption, t.unit)
                parents.append(Parent(kind="table", page_start=t.page_start, page_end=t.page_end,
                                      content=t.markdown, heading_path=path_texts(), title=t.caption,
                                      part=pc.part, document_type=_doc_type(pc), table=t, unit=t.unit,
                                      statement_type=t.statement_type, is_consolidated=t.is_consolidated,
                                      storage_url=pc.storage_url))
                add_text(pc, f"[Table: {t.caption or 'untitled'} — see table on p.{t.page_start}]")
            elif b.type == "image" and b.image and b.image.is_informative:
                im = b.image
                ocr_dup = False
                if im.markdown:
                    w = _words(im.markdown)
                    ocr_dup = bool(w) and len(w & page_text_words) / len(w) > 0.7
                body = "\n".join(filter(None, [
                    f"## {im.title}" if im.title else None, im.description,
                    ("Key facts: " + "; ".join(im.key_facts)) if im.key_facts else None,
                    None if ocr_dup else im.markdown]))
                parents.append(Parent(kind="image", page_start=pc.page_number, page_end=pc.page_number,
                                      content=body, heading_path=path_texts(), title=im.title or None,
                                      part=pc.part, document_type="ocr", unit=im.unit or pc.unit,
                                      image={**im.model_dump(), "ocr_duplicates_text": ocr_dup},
                                      storage_url=im.storage_url))
        # whole-page visuals of scanned pages / image files: keep the vision
        # description as an extra searchable child of the page's first table
        # (or of the page's section)
        if pc.page_visual and pc.page_visual.is_informative and pc.page_visual.description:
            pv = pc.page_visual
            target = next((p for p in reversed(parents) if p.kind == "table" and p.page_start == pc.page_number), None)
            text = "\n".join(filter(None, [pv.title, pv.description,
                                            ("Key facts: " + "; ".join(pv.key_facts)) if pv.key_facts else None]))
            if target is not None:
                target.image = {"page_visual": pv.model_dump()}
            else:
                add_text(pc, text)
    close_section()
    # "standalone" is only meaningful when the document ALSO has consolidated
    # statements (Indian reports publish both); otherwise the scope is unknown
    if not any(p.is_consolidated for p in parents if p.kind == "table"):
        for p in parents:
            if p.kind == "table" and p.is_consolidated is False:
                p.is_consolidated = None
                if p.table:
                    p.table.is_consolidated = None
    return parents


def build_children(ex: DocExtraction, parents: list[Parent]) -> None:
    """Fill `parent.children` (descriptions are added later by describe.py)."""
    for p in parents:
        hdr = ctx_header(ex, p.page_start, p.page_end, p.part, p.heading_path)
        if p.kind == "section":
            for piece in split_tokens(p.content, CHILD_TOKENS, CHILD_OVERLAP_TOKENS):
                if substantive_tokens(piece) < 25:
                    continue                 # only placeholders / headings → not worth a vector
                p.children.append(Child(f"{hdr}\n{piece}", "text", p.page_start, p.page_end, p.document_type))
        elif p.kind == "table" and p.table:
            t = p.table
            scope = {True: "Consolidated", False: "Standalone"}.get(t.is_consolidated, "")
            stmt = (t.statement_type or "").replace("_", " ")
            thdr = " · ".join(filter(None, [hdr, f"{scope} {stmt}".strip(), f"unit {t.unit}" if t.unit else None]))
            rows = t.rows or []
            for i in range(0, max(len(rows), 1), ROWS_PER_CHILD):
                md = to_markdown(t.headers, rows[i:i + ROWS_PER_CHILD], t.caption, t.unit)
                p.children.append(Child(f"{thdr}\n{md}", "table_rows", p.page_start, p.page_end, p.document_type))
            pv = (p.image or {}).get("page_visual")
            if pv:
                text = "\n".join(filter(None, [pv.get("title"), pv.get("description"),
                                                "Key facts: " + "; ".join(pv.get("key_facts") or [])]))
                p.children.append(Child(f"{thdr}\n{text}", "image_description", p.page_start, p.page_end, "ocr"))
        elif p.kind == "image" and p.image:
            im = p.image
            desc = "\n".join(filter(None, [im.get("title"), im.get("description"),
                                            ("Key facts: " + "; ".join(im["key_facts"])) if im.get("key_facts") else None]))
            p.children.append(Child(f"{hdr}\n[{im.get('kind', 'visual')}] {desc}", "image_description",
                                    p.page_start, p.page_end, "ocr"))
            if im.get("markdown") and not im.get("ocr_duplicates_text"):
                for piece in split_tokens(im["markdown"], CHILD_TOKENS, CHILD_OVERLAP_TOKENS):
                    p.children.append(Child(f"{hdr}\n{piece}", "image_ocr", p.page_start, p.page_end, "ocr"))


def table_context_header(ex: DocExtraction, p: Parent) -> str:
    """Header used for table description children."""
    t = p.table
    scope = {True: "Consolidated", False: "Standalone"}.get(t.is_consolidated if t else None, "")
    stmt = ((t.statement_type if t else None) or "").replace("_", " ")
    return " · ".join(filter(None, [ctx_header(ex, p.page_start, p.page_end, p.part, p.heading_path),
                                    f"{scope} {stmt}".strip(), f"unit {p.unit}" if p.unit else None]))


__all__ = ["Parent", "Child", "build_parents", "build_children", "ntok", "clean_caption",
           "ctx_header", "doc_header", "table_context_header", "Block"]
