/**
 * Retrieval: sub-queries → embeddings → hybrid_search (vector + full-text, RRF)
 * with metadata filters → group child chunks by parent → fetch parents.
 *
 * Small chunks are what we *search*; parents (whole section / table / image
 * OCR / document summary) are what the model *reads* — the parent-child
 * pattern from ingestion. A parent hit by several chunks ranks higher.
 *
 * Optional (RERANK=1): a larger candidate pool is reordered by Cohere Rerank
 * (rerank.ts), per sub-query. Off by default: it did not help on the golden set.
 */
import "server-only";
import { createOpenAI } from "@ai-sdk/openai";
import { embedMany } from "ai";
import { env } from "../env";
import { supabase } from "../supabase";
import type { ChunkHit, Evidence, QueryPlan, SubQuery } from "../types";
import type { CorpusDoc } from "./corpus";
import { rerank, rerankAvailable } from "./rerank";

const LONG_PARENT_CHARS = 7000; // ~1.7k tokens: above this, send the matched pieces instead
const CONTEXT_BUDGET_CHARS = 40000; // ~10k tokens in total: keeps latency and cost bounded
const MIN_PARENTS = 4; // relax filters until at least this many distinct parents are found

/** Tunable retrieval settings (defaults chosen by the eval in eval/run_retrieval_eval.py). */
export interface RetrieveOptions {
  matchCount: number; // chunks per search
  maxParents: number; // evidence blocks given to the model
  maxPerSection: number; // parents sharing one (file, section heading)
  rerank: boolean; // Cohere rerank of a larger candidate pool
  poolSize: number; // candidate parents sent to the reranker (all sub-queries)
  minRerankScore: number; // drop candidates the reranker scores below this (0 = keep all)
  /** Text embedded for the vector search: the user's standalone question, the router's
   *  keyword query, or both. Full-text search always uses the keyword query. */
  embedWith: "question" | "query" | "both";
}

/**
 * Defaults chosen on the golden set (eval/RESULTS: 40 specific questions):
 *   embed "both" (question + keywords), no rerank → hit@8 0.925, MRR 0.681
 *   embed "query" (keywords only)                  → hit@8 0.900, MRR 0.597
 *   embed "both" + Cohere rerank-v3.5              → hit@8 0.875, MRR 0.580, +1 s
 * Cohere stays available (RERANK=1 + COHERE_API_KEY) but is off by default.
 */
export const DEFAULT_OPTIONS: RetrieveOptions = {
  matchCount: 24,
  maxParents: 8,
  maxPerSection: 2,
  rerank: process.env.RERANK === "1",
  poolSize: 20,
  minRerankScore: 0,
  embedWith: "both",
};

interface Filters {
  companies: string[] | null;
  fiscalYears: string[] | null;
  fileName: string | null;
  statementTypes: string[] | null;
  consolidated: boolean | null;
}

async function search(embedding: number[], text: string, f: Filters, matchCount: number, attempt = 0): Promise<ChunkHit[]> {
  const { data, error } = await supabase().rpc("hybrid_search", {
    query_embedding: JSON.stringify(embedding),
    query_text: text,
    match_count: matchCount,
    filter_companies: f.companies,
    filter_fy: f.fiscalYears,
    filter_file: f.fileName,
    filter_statements: f.statementTypes,
    filter_consolidated: f.consolidated,
  });
  if (error) {
    // Free-tier Postgres: the first query on a cold cache can exceed the API
    // role's statement timeout while vectors are read from disk. The retry hits
    // a warm cache.
    if (attempt === 0 && /statement timeout/i.test(error.message)) return search(embedding, text, f, matchCount, 1);
    throw new Error(`hybrid_search failed: ${error.message}`);
  }
  return (data ?? []) as ChunkHit[];
}

/**
 * Searches with the router's filters, relaxing them step by step when they
 * return too little (e.g. a statement tag that the table did not get, or a
 * question about FY23 numbers that only appear as comparatives in FY24).
 */
async function searchWithFallback(embedding: number[], sq: SubQuery, matchCount: number): Promise<{ hits: ChunkHit[]; relaxed: string[] }> {
  const ladder: { drop: string; f: Filters }[] = [
    { drop: "", f: { ...sq } },
    { drop: "statement/scope filter", f: { ...sq, statementTypes: null, consolidated: null } },
    { drop: "fiscal-year filter", f: { ...sq, statementTypes: null, consolidated: null, fiscalYears: null } },
  ];
  const relaxed: string[] = [];
  let hits: ChunkHit[] = [];
  const seen = new Set<string>();
  for (const step of ladder) {
    const key = JSON.stringify(step.f);
    if (seen.has(key)) continue; // nothing to relax at this step
    seen.add(key);
    if (step.drop) relaxed.push(step.drop);
    const found = await search(embedding, sq.query, step.f, matchCount);
    // keep earlier (stricter) hits first, add new ones
    const ids = new Set(hits.map((h) => h.id));
    hits = [...hits, ...found.filter((h) => !ids.has(h.id))];
    // Enough distinct sources? (Counting chunks stopped too early: several chunks of
    // one table could end the ladder with only 1–2 parents.)
    if (new Set(hits.map((h) => h.parent_id)).size >= MIN_PARENTS) break;
  }
  return { hits, relaxed };
}

interface ParentScore {
  parentId: number;
  score: number;
  similarity: number;
  hits: ChunkHit[];
  subQuery: number;
}

/** Parent score = best child + 30% of the others (several matching rows ⇒ stronger, but bounded). */
function groupByParent(hits: ChunkHit[], subQuery: number): ParentScore[] {
  const by = new Map<number, ChunkHit[]>();
  for (const h of hits) by.set(h.parent_id, [...(by.get(h.parent_id) ?? []), h]);
  return [...by.entries()]
    .map(([parentId, hs]) => {
      const scores = hs.map((h) => h.score).sort((a, b) => b - a);
      return {
        parentId,
        score: scores[0] + 0.3 * scores.slice(1).reduce((a, b) => a + b, 0),
        similarity: Math.max(...hs.map((h) => h.similarity)),
        hits: hs,
        subQuery,
      };
    })
    .sort((a, b) => b.score - a.score);
}

export interface RetrievalResult {
  evidence: Evidence[];
  maxSimilarity: number;
  relaxed: string[];
  reranked: boolean;
  candidates: number; // parents considered before the final cut
}

/** Diversity-capped selection of parents, an equal budget per sub-query. */
function selectParents(results: { hits: ChunkHit[] }[], perQuery: number, maxPerSection: number): ParentScore[] {
  const chosen = new Map<number, ParentScore>();
  const perSection = new Map<string, number>();
  results.forEach((r, i) => {
    let taken = 0;
    for (const p of groupByParent(r.hits, i)) {
      if (taken >= perQuery) break;
      if (chosen.has(p.parentId)) continue;
      // Diversity: long repeated schedules (e.g. "Form AOC-1" over 8 pages)
      // would otherwise crowd out the page that answers the question.
      const key = `${p.hits[0].file_name}|${p.hits[0].section ?? p.parentId}`;
      if ((perSection.get(key) ?? 0) >= maxPerSection) continue;
      perSection.set(key, (perSection.get(key) ?? 0) + 1);
      chosen.set(p.parentId, p);
      taken++;
    }
  });
  return [...chosen.values()];
}

type ParentRow = {
  id: number;
  kind: Evidence["kind"];
  title: string | null;
  caption: string | null;
  page_start: number;
  page_end: number;
  content: string | null;
  unit: string | null;
  statement_type: Evidence["statementType"];
  is_consolidated: boolean | null;
  description: { title?: string; description?: string } | null;
  storage_url: string | null;
};

/** The text a parent contributes: whole parent, or only its matched pieces when very long. */
function matchedText(r: ParentScore): string {
  return r.hits
    .slice()
    .sort((a, b) => a.page_start - b.page_start || a.id - b.id)
    .map((h) => h.content)
    .join("\n…\n");
}

export async function retrieve(plan: QueryPlan, corpus: CorpusDoc[], opts: Partial<RetrieveOptions> = {}): Promise<RetrievalResult> {
  const o: RetrieveOptions = { ...DEFAULT_OPTIONS, ...opts };
  const sqs = plan.subQueries;
  const empty = { evidence: [], maxSimilarity: 0, relaxed: [], reranked: false, candidates: 0 };
  if (sqs.length === 0) return empty;

  const openai = createOpenAI({ apiKey: env.openaiKey() });
  const { embeddings } = await embedMany({
    model: openai.embeddingModel(env.embedModel()),
    values: sqs.map((s) => {
      // For comparisons, name the side so each sub-query's vector differs.
      const side = sqs.length > 1 ? ` (${[s.companies?.join(", "), s.fiscalYears?.join(", ")].filter(Boolean).join(" ")})` : "";
      if (o.embedWith === "question") return plan.standaloneQuestion + side;
      if (o.embedWith === "both") return `${plan.standaloneQuestion}${side}\n${s.query}`;
      return s.query;
    }),
  });
  const results = await Promise.all(sqs.map((sq, i) => searchWithFallback(embeddings[i], sq, o.matchCount)));
  const relaxed = [...new Set(results.flatMap((r) => r.relaxed))];

  // Candidate pool: bigger when a reranker will cut it down.
  const budget = o.rerank ? o.poolSize : o.maxParents;
  const perQuery = Math.max(3, Math.floor(budget / sqs.length));
  let ranked = selectParents(results, perQuery, o.maxPerSection);
  if (ranked.length === 0) return { ...empty, relaxed };

  const { data: parents, error } = await supabase()
    .from("parents")
    .select("id, kind, title, caption, page_start, page_end, content, unit, statement_type, is_consolidated, description, storage_url")
    .in("id", ranked.map((p) => p.parentId));
  if (error) throw new Error(`Could not load sources: ${error.message}`);
  const byId = new Map(((parents ?? []) as ParentRow[]).map((p) => [p.id, p]));
  const candidates = ranked.length;

  let reranked = false;
  if (o.rerank && rerankAvailable() && ranked.length > 1) {
    try {
      // One rerank call per sub-query, in parallel: each side of a comparison is
      // scored against its own query and keeps its own share of the context.
      const keepPer = Math.max(2, Math.floor(o.maxParents / sqs.length));
      const perSq = await Promise.all(
        sqs.map(async (sq, i) => {
          const mine = ranked.filter((r) => r.subQuery === i);
          if (mine.length <= 1) return mine;
          const scope = [sq.companies?.join(", "), sq.fiscalYears?.join(", ")].filter(Boolean).join(" ");
          const query = sqs.length > 1 ? `${sq.query}${scope ? ` (${scope})` : ""}` : plan.standaloneQuestion;
          const res = await rerank(
            query,
            mine.map((r) => {
              const p = byId.get(r.parentId);
              const title = p?.title ?? p?.caption ?? p?.description?.title ?? "";
              const body = p?.content && p.content.length <= LONG_PARENT_CHARS ? p.content : matchedText(r);
              return { key: String(r.parentId), text: `${r.hits[0].file_name} p.${p?.page_start ?? r.hits[0].page_start}${title ? ` · ${title}` : ""}${p?.unit ? ` · ${p.unit}` : ""}\n${body}` };
            }),
            keepPer,
          );
          const byKey = new Map(mine.map((r) => [String(r.parentId), r]));
          const kept = res.filter((x, j) => j === 0 || x.score >= o.minRerankScore).map((x) => byKey.get(x.key)!);
          return kept;
        }),
      );
      // Interleave the sub-queries' lists so a cut at maxParents stays balanced.
      const out: ParentScore[] = [];
      for (let j = 0; out.length < o.maxParents && perSq.some((l) => j < l.length); j++)
        for (const l of perSq) if (j < l.length && out.length < o.maxParents) out.push(l[j]);
      ranked = out;
      reranked = true;
    } catch (e) {
      console.warn("rerank failed, using search order:", (e as Error).message);
      ranked = ranked.slice(0, o.maxParents);
    }
  } else {
    ranked = ranked.slice(0, o.maxParents);
  }

  const docsByFile = new Map(corpus.map((d) => [d.fileName, d]));
  const evidence: Evidence[] = [];
  let used = 0;
  for (const r of ranked) {
    const p = byId.get(r.parentId);
    if (!p) continue;
    const first = r.hits[0];
    const doc = docsByFile.get(first.file_name);
    const full = p.content ?? "";
    let text = full.length > LONG_PARENT_CHARS ? matchedText(r) : full;
    // Over budget: fall back to the matched pieces; skip the block if even those don't fit.
    if (used + text.length > CONTEXT_BUDGET_CHARS) text = matchedText(r);
    if (used + text.length > CONTEXT_BUDGET_CHARS && evidence.length > 0) continue;
    used += text.length;
    evidence.push({
      parentId: r.parentId,
      kind: p.kind,
      fileName: first.file_name,
      company: doc?.company ?? first.company_slug,
      fiscalYear: doc?.period && doc.period !== "FY" ? `${doc.period} ${first.fiscal_year}` : first.fiscal_year,
      pageStart: p.page_start,
      pageEnd: p.page_end,
      title: p.title ?? p.caption ?? p.description?.title ?? null,
      unit: p.unit,
      statementType: p.statement_type,
      isConsolidated: p.is_consolidated,
      documentType: r.hits.some((h) => h.document_type === "ocr") ? "ocr" : "text",
      text,
      aiSummary: p.kind === "table" || p.kind === "image" ? (p.description?.description ?? null) : null,
      similarity: r.similarity,
      score: r.score,
      sourceUrl: doc?.storageUrl ? `${doc.storageUrl}#page=${p.page_start}` : null,
      imageUrl: p.storage_url ?? null,
      subQuery: r.subQuery,
    });
  }
  return {
    evidence,
    maxSimilarity: evidence.length ? Math.max(...evidence.map((e) => e.similarity)) : 0,
    relaxed,
    reranked,
    candidates,
  };
}
