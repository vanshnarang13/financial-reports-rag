/**
 * POST /api/eval/retrieve — evaluation only (eval/run_retrieval_eval.py).
 * Runs the same router + retrieval as /api/chat and returns the ranked parent
 * ids, so retrieval metrics measure the real pipeline. Disabled (404) unless
 * ENABLE_EVAL_API=1, which is set only in local .env.local, never on Vercel.
 *
 * Body: { question, plan?, options? } — pass `plan` to reuse a routed plan, so
 * different retrieval settings are compared on identical sub-queries.
 */
import { z } from "zod";
import { loadCorpus } from "@/lib/rag/corpus";
import { retrieve } from "@/lib/rag/retrieve";
import { routeQuery } from "@/lib/rag/router";
import type { QueryPlan } from "@/lib/types";

export const runtime = "nodejs";
export const maxDuration = 60;

const Body = z.object({
  question: z.string().min(1).max(2000),
  plan: z.any().optional(),
  options: z
    .object({
      matchCount: z.number().int().min(4).max(80),
      maxParents: z.number().int().min(1).max(20),
      maxPerSection: z.number().int().min(1).max(20),
      rerank: z.boolean(),
      poolSize: z.number().int().min(2).max(40),
      minRerankScore: z.number().min(0).max(1),
      embedWith: z.enum(["question", "query", "both"]),
    })
    .partial()
    .optional(),
});

export async function POST(req: Request) {
  if (process.env.ENABLE_EVAL_API !== "1") return new Response("Not found", { status: 404 });
  const body = Body.parse(await req.json());
  const corpus = await loadCorpus();
  const t0 = Date.now();
  const plan: QueryPlan = body.plan ?? (await routeQuery([{ role: "user", text: body.question }], corpus));
  const tRoute = Date.now() - t0;
  const r = await retrieve(plan, corpus, body.options ?? {});
  return Response.json({
    plan,
    route_ms: tRoute,
    retrieve_ms: Date.now() - t0 - tRoute,
    reranked: r.reranked,
    candidates: r.candidates,
    maxSimilarity: r.maxSimilarity,
    evidence: r.evidence.map((e) => ({
      parentId: e.parentId,
      fileName: e.fileName,
      pageStart: e.pageStart,
      pageEnd: e.pageEnd,
      kind: e.kind,
      subQuery: e.subQuery,
    })),
  });
}
