"""
Corpus catalogue: the documents that are indexed, loaded once from the
`documents` table and cached in memory (10 min). Used by the router (so it only
produces filters that exist) and to answer metadata questions.
"""
from __future__ import annotations

import time

from .. import supabase
from ..models import CorpusDoc

TTL_S = 10 * 60
_cache: tuple[float, list[CorpusDoc]] | None = None


async def load_corpus() -> list[CorpusDoc]:
    global _cache
    if _cache and time.monotonic() - _cache[0] < TTL_S:
        return _cache[1]
    try:
        rows = await supabase.select(
            "documents",
            {
                "select": "file_name,company,company_slug,fiscal_year,period,doc_kind,page_count,summary,storage_url",
                "status": "eq.done",
                "order": "file_name",
            },
        )
    except supabase.SupabaseError as e:
        raise RuntimeError(f"Could not load the document list: {e}") from e
    docs = [
        CorpusDoc(
            fileName=d["file_name"],
            company=d["company"],
            companySlug=d["company_slug"],
            fiscalYear=d["fiscal_year"],
            period=d["period"],
            docKind=d["doc_kind"],
            pageCount=d["page_count"],
            summary=d["summary"],
            storageUrl=d["storage_url"],
        )
        for d in rows
    ]
    _cache = (time.monotonic(), docs)
    return docs


def describe_corpus(docs: list[CorpusDoc]) -> str:
    """Compact listing for prompts: one line per company with its reports."""
    by_company: dict[str, list[CorpusDoc]] = {}
    for d in docs:
        by_company.setdefault(d.companySlug, []).append(d)
    lines = []
    for slug, ds in by_company.items():
        files = "; ".join(
            f"{d.fileName} ({d.fiscalYear}{' ' + d.period if d.period and d.period != 'FY' else ''}, {d.docKind or 'report'})"
            for d in ds
        )
        lines.append(f"- {ds[0].company} [slug: {slug}]: {files}")
    return "\n".join(lines)
