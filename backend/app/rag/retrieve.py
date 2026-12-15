"""
Retrieval: sub-queries → embeddings → hybrid_search (vector + full-text, RRF)
with metadata filters → group child chunks by parent → fetch parents.

Small chunks are what we *search*; parents (whole section / table / image OCR /
document summary) are what the model *reads* — the parent-child pattern from
ingestion. A parent hit by several chunks ranks higher.

Optional (RERANK=1): a larger candidate pool is reordered by Cohere Rerank
(rerank.py), per sub-query. Off by default: it did not help on the golden set.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .. import supabase
from ..config import settings
from ..llm import openai_client
from ..models import CorpusDoc, Evidence, QueryPlan, RetrievalResult, SubQuery
from .rerank import RerankCandidate, rerank, rerank_available

log = logging.getLogger("rag.retrieve")

LONG_PARENT_CHARS = 7000  # ~1.7k tokens: above this, send the matched pieces instead
CONTEXT_BUDGET_CHARS = 40000  # ~10k tokens in total: keeps latency and cost bounded
MIN_PARENTS = 4  # relax filters until at least this many distinct parents are found


class RetrieveOptions(BaseModel):
    """
    Tunable retrieval settings. Defaults chosen on the golden set (40 specific questions):
      embed "both" (question + keywords), no rerank → hit@8 0.925, MRR 0.681
      embed "query" (keywords only)                  → hit@8 0.900, MRR 0.597
      embed "both" + Cohere rerank-v3.5              → hit@8 0.875, MRR 0.580, +1 s
    """

    matchCount: int = Field(24, ge=4, le=80)  # chunks per search
    maxParents: int = Field(8, ge=1, le=20)  # evidence blocks given to the model
    maxPerSection: int = Field(2, ge=1, le=20)  # parents sharing one (file, section heading)
    rerank: bool = Field(default_factory=lambda: settings().rerank_default)  # Cohere rerank of a larger pool
    poolSize: int = Field(20, ge=2, le=40)  # candidate parents sent to the reranker (all sub-queries)
    minRerankScore: float = Field(0.0, ge=0, le=1)  # drop candidates the reranker scores below this
    # Text embedded for the vector search: the user's standalone question, the router's
    # keyword query, or both. Full-text search always uses the keyword query.
    embedWith: Literal["question", "query", "both"] = "both"

    model_config = {"extra": "forbid"}


def _filters(sq: SubQuery) -> dict[str, Any]:
    return {
        "companies": sq.companies,
        "fiscalYears": sq.fiscalYears,
        "fileName": sq.fileName,
        "statementTypes": sq.statementTypes,
        "consolidated": sq.consolidated,
    }


async def search(embedding: list[float], text: str, f: dict[str, Any], match_count: int, attempt: int = 0) -> list[dict]:
    try:
        return await supabase.rpc(
            "hybrid_search",
            {
                "query_embedding": json.dumps(embedding),
                "query_text": text,
                "match_count": match_count,
                "filter_companies": f["companies"],
                "filter_fy": f["fiscalYears"],
                "filter_file": f["fileName"],
                "filter_statements": f["statementTypes"],
                "filter_consolidated": f["consolidated"],
            },
        ) or []
    except supabase.SupabaseError as e:
        # Free-tier Postgres: the first query on a cold cache can exceed the API
        # role's statement timeout while vectors are read from disk. The retry hits
        # a warm cache.
        if attempt == 0 and "statement timeout" in str(e).lower():
            return await search(embedding, text, f, match_count, 1)
        raise RuntimeError(f"hybrid_search failed: {e}") from e


async def search_with_fallback(embedding: list[float], sq: SubQuery, match_count: int) -> tuple[list[dict], list[str]]:
    """
    Searches with the router's filters, relaxing them step by step when they
    return too little (e.g. a statement tag that the table did not get, or a
    question about FY23 numbers that only appear as comparatives in FY24).
    """
    base = _filters(sq)
    ladder = [
        ("", base),
        ("statement/scope filter", {**base, "statementTypes": None, "consolidated": None}),
        ("fiscal-year filter", {**base, "statementTypes": None, "consolidated": None, "fiscalYears": None}),
    ]
    relaxed: list[str] = []
    hits: list[dict] = []
    seen: set[str] = set()
    for drop, f in ladder:
        key = json.dumps(f, sort_keys=True)
        if key in seen:  # nothing to relax at this step
            continue
        seen.add(key)
        if drop:
            relaxed.append(drop)
        found = await search(embedding, sq.query, f, match_count)
        # keep earlier (stricter) hits first, add new ones
        ids = {h["id"] for h in hits}
        hits += [h for h in found if h["id"] not in ids]
        # Enough distinct sources? (Counting chunks stopped too early: several chunks of
        # one table could end the ladder with only 1–2 parents.)
        if len({h["parent_id"] for h in hits}) >= MIN_PARENTS:
            break
    return hits, relaxed


@dataclass
class ParentScore:
    parentId: int
    score: float
    similarity: float
    hits: list[dict] = field(default_factory=list)
    subQuery: int = 0


def group_by_parent(hits: list[dict], sub_query: int) -> list[ParentScore]:
    """Parent score = best child + 30% of the others (several matching rows ⇒ stronger, but bounded)."""
    by: dict[int, list[dict]] = {}
    for h in hits:
        by.setdefault(h["parent_id"], []).append(h)
    out = []
    for pid, hs in by.items():
        scores = sorted((h["score"] for h in hs), reverse=True)
        out.append(
            ParentScore(
                parentId=pid,
                score=scores[0] + 0.3 * sum(scores[1:]),
                similarity=max(h["similarity"] for h in hs),
                hits=hs,
                subQuery=sub_query,
            )
        )
    return sorted(out, key=lambda p: -p.score)  # stable, like Array.sort


def select_parents(results: list[list[dict]], per_query: int, max_per_section: int) -> list[ParentScore]:
    """Diversity-capped selection of parents, an equal budget per sub-query."""
    chosen: dict[int, ParentScore] = {}
    per_section: dict[str, int] = {}
    for i, hits in enumerate(results):
        taken = 0
        for p in group_by_parent(hits, i):
            if taken >= per_query:
                break
            if p.parentId in chosen:
                continue
            # Diversity: long repeated schedules (e.g. "Form AOC-1" over 8 pages)
            # would otherwise crowd out the page that answers the question.
            first = p.hits[0]
            key = f"{first['file_name']}|{first['section'] if first['section'] is not None else p.parentId}"
            if per_section.get(key, 0) >= max_per_section:
                continue
            per_section[key] = per_section.get(key, 0) + 1
            chosen[p.parentId] = p
            taken += 1
    return list(chosen.values())


def matched_text(r: ParentScore) -> str:
    """The text a parent contributes when it is very long: only its matched pieces."""
    return "\n…\n".join(h["content"] for h in sorted(r.hits, key=lambda h: (h["page_start"], h["id"])))


def _title(p: Optional[dict]) -> Optional[str]:
    if not p:
        return None
    return p.get("title") or p.get("caption") or ((p.get("description") or {}).get("title")) or None


def _embed_texts(plan: QueryPlan, o: RetrieveOptions) -> list[str]:
    sqs = plan.subQueries
    out = []
    for s in sqs:
        # For comparisons, name the side so each sub-query's vector differs.
        side = ""
        if len(sqs) > 1:
            side = " (" + " ".join(x for x in [", ".join(s.companies or []), ", ".join(s.fiscalYears or [])] if x) + ")"
        if o.embedWith == "question":
            out.append(plan.standaloneQuestion + side)
        elif o.embedWith == "both":
            out.append(f"{plan.standaloneQuestion}{side}\n{s.query}")
        else:
            out.append(s.query)
    return out


async def _rerank_pool(plan: QueryPlan, ranked: list[ParentScore], by_id: dict[int, dict], o: RetrieveOptions) -> list[ParentScore]:
    """One rerank call per sub-query, in parallel: each side of a comparison is
    scored against its own query and keeps its own share of the context."""
    sqs = plan.subQueries
    keep_per = max(2, o.maxParents // len(sqs))

    async def one(i: int, sq: SubQuery) -> list[ParentScore]:
        mine = [r for r in ranked if r.subQuery == i]
        if len(mine) <= 1:
            return mine
        scope = " ".join(x for x in [", ".join(sq.companies or []), ", ".join(sq.fiscalYears or [])] if x)
        query = f"{sq.query}{f' ({scope})' if scope else ''}" if len(sqs) > 1 else plan.standaloneQuestion
        cands = []
        for r in mine:
            p = by_id.get(r.parentId) or {}
            title = _title(p) or ""
            content = p.get("content")
            body = content if content and len(content) <= LONG_PARENT_CHARS else matched_text(r)
            head = f"{r.hits[0]['file_name']} p.{p.get('page_start') or r.hits[0]['page_start']}"
            head += f" · {title}" if title else ""
            head += f" · {p['unit']}" if p.get("unit") else ""
            cands.append(RerankCandidate(key=str(r.parentId), text=f"{head}\n{body}"))
        res = await rerank(query, cands, keep_per)
        by_key = {str(r.parentId): r for r in mine}
        return [by_key[k] for j, (k, score) in enumerate(res) if j == 0 or score >= o.minRerankScore]

    per_sq = await asyncio.gather(*(one(i, sq) for i, sq in enumerate(sqs)))
    # Interleave the sub-queries' lists so a cut at maxParents stays balanced.
    out: list[ParentScore] = []
    j = 0
    while len(out) < o.maxParents and any(j < len(l) for l in per_sq):
        for l in per_sq:
            if j < len(l) and len(out) < o.maxParents:
                out.append(l[j])
        j += 1
    return out


async def retrieve(plan: QueryPlan, corpus: list[CorpusDoc], opts: Optional[RetrieveOptions] = None) -> RetrievalResult:
    o = opts or RetrieveOptions()
    sqs = plan.subQueries
    if not sqs:
        return RetrievalResult()

    emb = await openai_client().embeddings.create(model=settings().embed_model, input=_embed_texts(plan, o))
    embeddings = [d.embedding for d in sorted(emb.data, key=lambda d: d.index)]
    results = await asyncio.gather(*(search_with_fallback(embeddings[i], sq, o.matchCount) for i, sq in enumerate(sqs)))
    relaxed = list(dict.fromkeys(x for _, rel in results for x in rel))

    # Candidate pool: bigger when a reranker will cut it down.
    budget = o.poolSize if o.rerank else o.maxParents
    per_query = max(3, budget // len(sqs))
    ranked = select_parents([hits for hits, _ in results], per_query, o.maxPerSection)
    if not ranked:
        return RetrievalResult(relaxed=relaxed)

    try:
        parents = await supabase.select(
            "parents",
            {
                "select": "id,kind,title,caption,page_start,page_end,content,unit,statement_type,is_consolidated,description,storage_url",
                "id": f"in.({','.join(str(p.parentId) for p in ranked)})",
            },
        )
    except supabase.SupabaseError as e:
        raise RuntimeError(f"Could not load sources: {e}") from e
    by_id = {p["id"]: p for p in parents}
    candidates = len(ranked)

    reranked = False
    if o.rerank and rerank_available() and len(ranked) > 1:
        try:
            ranked = await _rerank_pool(plan, ranked, by_id, o)
            reranked = True
        except Exception as e:  # network/quota: fall back to search order
            log.warning("rerank failed, using search order: %s", e)
            ranked = ranked[: o.maxParents]
    else:
        ranked = ranked[: o.maxParents]

    docs_by_file = {d.fileName: d for d in corpus}
    evidence: list[Evidence] = []
    used = 0
    for r in ranked:
        p = by_id.get(r.parentId)
        if not p:
            continue
        first = r.hits[0]
        doc = docs_by_file.get(first["file_name"])
        full = p.get("content") or ""
        text = matched_text(r) if len(full) > LONG_PARENT_CHARS else full
        # Over budget: fall back to the matched pieces; skip the block if even those don't fit.
        if used + len(text) > CONTEXT_BUDGET_CHARS:
            text = matched_text(r)
        if used + len(text) > CONTEXT_BUDGET_CHARS and evidence:
            continue
        used += len(text)
        evidence.append(
            Evidence(
                parentId=r.parentId,
                kind=p["kind"],
                fileName=first["file_name"],
                company=doc.company if doc else first["company_slug"],
                fiscalYear=f"{doc.period} {first['fiscal_year']}" if doc and doc.period and doc.period != "FY" else first["fiscal_year"],
                pageStart=p["page_start"],
                pageEnd=p["page_end"],
                title=_title(p),
                unit=p.get("unit"),
                statementType=p.get("statement_type"),
                isConsolidated=p.get("is_consolidated"),
                documentType="ocr" if any(h["document_type"] == "ocr" for h in r.hits) else "text",
                text=text,
                aiSummary=(p.get("description") or {}).get("description") if p["kind"] in ("table", "image") else None,
                similarity=r.similarity,
                score=r.score,
                sourceUrl=f"{doc.storageUrl}#page={p['page_start']}" if doc and doc.storageUrl else None,
                imageUrl=p.get("storage_url"),
                subQuery=r.subQuery,
            )
        )
    return RetrievalResult(
        evidence=evidence,
        maxSimilarity=max((e.similarity for e in evidence), default=0.0),
        relaxed=relaxed,
        reranked=reranked,
        candidates=candidates,
    )
