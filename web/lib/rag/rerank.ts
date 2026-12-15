/**
 * Cohere Rerank (rerank-v3.5). Hybrid search ranks by text/vector similarity,
 * which cannot tell "a schedule that mentions Adani Renewable Energy a hundred
 * times" from "the page that states the operational capacity". A cross-encoder
 * reranker reads the question and each candidate together and scores how well
 * the candidate answers it.
 *
 * Why Cohere instead of an LLM reranker: one fast call (~0.2–0.5 s), priced per
 * search instead of per token, handles Markdown tables, and no GPT tokens.
 * Needs COHERE_API_KEY; without it retrieval falls back to search order.
 */
import "server-only";

export interface RerankCandidate {
  key: string;
  text: string; // header line + parent text (or its matched pieces)
}

export interface RerankResult {
  key: string;
  score: number; // Cohere relevance score, 0–1
}

const MODEL = process.env.COHERE_RERANK_MODEL?.trim() || "rerank-v3.5";
const MAX_DOC_CHARS = 6000; // rerank-v3.5 reads up to 4,096 tokens per document; longer ones are truncated

export function rerankAvailable(): boolean {
  return Boolean(process.env.COHERE_API_KEY?.trim());
}

export async function rerank(query: string, cands: RerankCandidate[], topN: number): Promise<RerankResult[]> {
  const res = await fetch("https://api.cohere.com/v2/rerank", {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${process.env.COHERE_API_KEY!.trim()}` },
    body: JSON.stringify({
      model: MODEL,
      query,
      documents: cands.map((c) => c.text.slice(0, MAX_DOC_CHARS)),
      top_n: Math.min(topN, cands.length),
    }),
    signal: AbortSignal.timeout(8000),
  });
  if (!res.ok) throw new Error(`Cohere rerank HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const data = (await res.json()) as { results: { index: number; relevance_score: number }[] };
  return data.results.map((r) => ({ key: cands[r.index].key, score: r.relevance_score }));
}
