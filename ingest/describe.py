"""Table descriptions (GPT or template) and document summaries.

Decision (implementation_plan.md, Revision 2; measured MRR 0.71 vs 0.64):
  * GPT description for statement tables and substantial numeric tables
    (≥10 rows and ≥50% numeric cells) → 1,162 of 3,706 tables
  * deterministic TEMPLATE for the rest (no API call, nothing can be invented)

GPT output is JSON {description, key_facts, synonyms}. Every number in a key
fact must exist in the table grid, otherwise the fact is dropped (hallucination
guard); counts are stored as facts_verified / facts_dropped.
Results are cached by content hash in .cache/describe/.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from ingest.chunk import Child, Parent, ctx_header, doc_header, ntok, table_context_header
from ingest.models import DocExtraction
from ingest.ocr.openai_vision import QuotaExhausted, _is_quota_error, _retryable

PROMPT_VERSION = "t1"
GPT_MIN_ROWS = 10
GPT_MIN_NUMERIC = 0.5
MAX_TABLE_TOKENS = 6000

TABLE_PROMPT = """You index financial tables for a search engine used by analysts.
Given a table and its context, return ONLY JSON:
{
 "description": "2-3 sentences: what the table is (statement/note name), entity, scope (standalone/consolidated), periods covered, unit, and the main line items. No figures in the description.",
 "key_facts": ["up to 10 important facts, each 'line item: value unit period' with the value copied EXACTLY from the table (totals and headline items first)"],
 "synonyms": ["up to 8 alternative terms analysts use for the main line items, e.g. 'debt' for borrowings, 'net profit' for profit after tax, 'revenue'/'turnover' for revenue from operations, 'capex' for purchase of property plant and equipment"]
}
Never invent numbers. Only use values present in the table."""

DOC_PROMPT = """Summarise what this document is for a search index. Return ONLY JSON:
{"summary": "3-4 sentences: company, document type, period covered, main contents/sections, and anything notable (e.g. scanned pages, units used)."}
Use only the information given."""

_NUM = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")


def _norm_num(s: str) -> str:
    return s.replace(",", "").replace("(", "").replace(")", "").lstrip("-").rstrip(".")


def _table_numbers(p: Parent) -> set[str]:
    t = p.table
    cells = [c for r in ([t.headers] + t.rows) for c in r] if t else []
    out = set()
    for c in cells:
        for m in _NUM.findall(c):
            out.add(_norm_num(m))
    return out


def verify_facts(facts: list[str], numbers: set[str]) -> tuple[list[str], int]:
    """Keep facts whose numbers all appear in the table (years like 2024 are allowed)."""
    kept, dropped = [], 0
    for f in facts:
        nums = [_norm_num(n) for n in _NUM.findall(f)]
        nums = [n for n in nums if n and not re.fullmatch(r"(19|20)\d{2}", n) and len(n.replace(".", "")) > 0]
        if all(n in numbers for n in nums):
            kept.append(f)
        else:
            dropped += 1
    return kept, dropped


def needs_gpt(p: Parent) -> bool:
    t = p.table
    return bool(t) and (bool(t.statement_type) or (len(t.rows) >= GPT_MIN_ROWS and t.numeric_ratio >= GPT_MIN_NUMERIC))


def template_description(ex: DocExtraction, p: Parent) -> str:
    """Deterministic description: every word comes from the table/metadata."""
    t = p.table
    labels = [r[0] for r in t.rows if r and r[0] and not re.fullmatch(r"[\d.,()\-\s%]*", r[0])]
    cols = [h for h in t.headers[1:] if h]
    scope = {True: "consolidated", False: "standalone"}.get(t.is_consolidated)
    m = ex.meta
    s = f'Table "{t.caption or "untitled"}" from {m.company or "the company"}\'s {m.fiscal_year or ""} {(m.doc_kind or "report").replace("_", " ")}'
    if scope:
        s += f" ({scope})"
    if t.unit:
        s += f", amounts in {t.unit}"
    s += "."
    if cols:
        s += f" Columns: {'; '.join(cols)}."
    if labels:
        s += f" Line items: {'; '.join(labels[:60])}."
    return s


class Describer:
    def __init__(self, api_key: str, model: str, cache_dir: Path, workers: int = 16):
        self.client = OpenAI(api_key=api_key, timeout=120)
        self.model = model
        self.cache = cache_dir / "describe"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.calls = 0

    @retry(reraise=True, stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=2, max=60),
           retry=retry_if_exception(_retryable))
    def _chat(self, system: str, user: str) -> dict:
        kwargs = {"reasoning_effort": "low"} if self.model.startswith(("gpt-5", "o")) else {"temperature": 0}
        resp = self.client.chat.completions.create(
            model=self.model, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs)
        self.calls += 1
        return json.loads(resp.choices[0].message.content or "{}")

    def _cached(self, kind: str, payload: str, system: str) -> dict:
        key = hashlib.sha256(f"{PROMPT_VERSION}|{self.model}|{kind}|{payload}".encode()).hexdigest()
        path = self.cache / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        try:
            data = self._chat(system, payload)
        except Exception as e:  # noqa: BLE001
            if _is_quota_error(e):
                raise QuotaExhausted(str(e)[:200]) from e
            raise
        path.write_text(json.dumps(data, ensure_ascii=False))
        return data

    # ------------------------------------------------------------- tables --
    def _describe_table(self, ex: DocExtraction, p: Parent) -> None:
        hdr = table_context_header(ex, p)
        if needs_gpt(p):
            md = p.table.markdown
            ids = md.split("\n")
            while ntok("\n".join(ids)) > MAX_TABLE_TOKENS and len(ids) > 10:
                ids = ids[: int(len(ids) * 0.8)]      # keep the top of very long tables
            try:
                d = self._cached("table", f"Context: {hdr}\n\n" + "\n".join(ids), TABLE_PROMPT)
                facts, dropped = verify_facts([str(f) for f in d.get("key_facts") or []], _table_numbers(p))
                syn = [str(x) for x in d.get("synonyms") or []]
                p.description = {"source": "gpt", "model": self.model, "description": d.get("description", ""),
                                 "key_facts": facts, "synonyms": syn, "facts_verified": len(facts),
                                 "facts_dropped": dropped}
            except QuotaExhausted:
                raise
            except Exception as e:  # noqa: BLE001 — fall back to template, never lose the table
                p.description = {"source": "template", "error": str(e)[:200],
                                 "description": template_description(ex, p)}
        else:
            p.description = {"source": "template", "description": template_description(ex, p)}
        d = p.description
        text = d["description"]
        if d.get("key_facts"):
            text += "\nKey facts: " + "; ".join(d["key_facts"])
        if d.get("synonyms"):
            text += "\nAlso known as: " + ", ".join(d["synonyms"])
        p.children.append(Child(f"{hdr}\n{text}", "table_description", p.page_start, p.page_end, p.document_type))

    # ----------------------------------------------------------- document --
    def _doc_summary(self, ex: DocExtraction, parents: list[Parent]) -> Parent:
        m = ex.meta
        parts = []
        for pc in ex.pages:
            if pc.part and pc.part not in parts:
                parts.append(pc.part)
        stmts = sorted({f"{'consolidated' if p.is_consolidated else 'standalone'} {p.statement_type.replace('_', ' ')}"
                        for p in parents if p.statement_type})
        ocr_pages = sum(1 for pc in ex.pages if pc.ocr_engine)
        units = sorted({pc.unit for pc in ex.pages if pc.unit})
        facts = (f"File name: {ex.source.file_name}\nCompany: {m.company}\nFiscal year: {m.fiscal_year}  Period: {m.period}\n"
                 f"Document type: {m.doc_kind}\nPages: {m.page_count} (OCR pages: {ocr_pages})\n"
                 f"Report parts: {', '.join(parts) or '-'}\nFinancial statements found: {', '.join(stmts) or '-'}\n"
                 f"Units: {', '.join(units) or '-'}")
        first = "\n".join(b.text for pc in ex.pages[:4] for b in pc.blocks if b.type != "table")[:4000]
        try:
            summary = self._cached("doc", f"{facts}\n\nFirst pages:\n{first}", DOC_PROMPT).get("summary", "")
        except QuotaExhausted:
            raise
        except Exception:  # noqa: BLE001
            summary = ""
        body = f"{summary}\n\n{facts}".strip()
        parent = Parent(kind="document", page_start=1, page_end=max(m.page_count, 1), content=body,
                        title=f"{m.company} {m.fiscal_year} {(m.doc_kind or '').replace('_', ' ')}",
                        document_type="text")
        parent.description = {"summary": summary}
        parent.children.append(Child(f"{doc_header(ex)} · {ex.source.file_name}\nDocument overview: {body}",
                                     "doc_summary", 1, max(m.page_count, 1), "text"))
        return parent

    def run(self, ex: DocExtraction, parents: list[Parent]) -> tuple[list[Parent], str]:
        tables = [p for p in parents if p.kind == "table"]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(lambda p: self._describe_table(ex, p), tables))
        doc = self._doc_summary(ex, parents)
        return [doc, *parents], doc.description.get("summary", "")


__all__ = ["Describer", "needs_gpt", "template_description", "verify_facts", "ctx_header"]
