/**
 * POST /api/chat — guarded RAG pipeline, streamed with the AI SDK UI message protocol.
 *
 *   1 validate (zod, sizes)        → 400
 *   2 rate limit (per IP)          → 429
 *   3 prompt-injection pre-check   → fixed refusal, no model call
 *   4 moderation  ∥  route (rewrite + intent + filters)   (in parallel)
 *        flagged → refusal · chitchat / out_of_scope → fixed reply
 *   5 retrieve (hybrid search per sub-query, parent expansion)
 *   6 relevance gate (no evidence / similarity below floor) → "not found"
 *   7 grounded generation with [S#] citations (streamed)
 *   8 verification: unknown citations, figures not traceable to a source,
 *     uncited factual answers → warning badge in the UI
 *
 * Data parts: data-plan, data-sources, data-cited, data-verification, data-guard;
 * data-status is transient (progress only).
 */
import { createUIMessageStream, createUIMessageStreamResponse, toUIMessageStream, type UIMessageStreamWriter } from "ai";
import { z } from "zod";
import { looksLikeInjection } from "@/lib/guard/injection";
import { moderate } from "@/lib/guard/moderate";
import { clientIp, rateLimit } from "@/lib/guard/ratelimit";
import { verifyAnswer } from "@/lib/guard/verify";
import { buildContext } from "@/lib/rag/context";
import { loadCorpus } from "@/lib/rag/corpus";
import { generateAnswer } from "@/lib/rag/generate";
import { retrieve } from "@/lib/rag/retrieve";
import { routeQuery } from "@/lib/rag/router";
import type { ChatUIMessage, GuardReason } from "@/lib/types";

export const runtime = "nodejs";
export const maxDuration = 60; // seconds (Vercel Hobby limit)

/**
 * Similarity floor for the relevance gate. Calibrated on the corpus: answerable
 * questions scored 0.26–0.59, clearly unrelated ones 0.10–0.20. Similarity can't
 * separate "right topic, wrong company" (Innovate Inc. scored 0.48), which the
 * router and the verification step handle; this is only the last safety net.
 */
const MIN_SIMILARITY = Number(process.env.RELEVANCE_MIN_SIMILARITY ?? 0.22);
const MAX_QUESTION_CHARS = 2000;

const Body = z.object({
  messages: z
    .array(
      z
        .object({
          role: z.enum(["user", "assistant", "system"]),
          parts: z.array(z.looseObject({ type: z.string() })).max(200),
        })
        .loose(),
    )
    .min(1)
    .max(40),
});

/** Plain text of a UI message (text parts only). */
function textOf(m: { parts: { type: string; text?: unknown }[] }): string {
  return m.parts
    .filter((p) => p.type === "text" && typeof p.text === "string")
    .map((p) => p.text as string)
    .join("")
    .trim();
}

const SCOPE = "Adani Green Energy (FY18–FY25 annual reports and the Q4 FY25 results), ReNew Energy Global (FY22–FY24) and Waaree Energies (FY23–FY24)";
const FIXED = {
  chitchat: `Hi! I answer questions about the indexed financial reports: ${SCOPE}. Ask about revenue, profit, cash flow, balance-sheet items, operations or strategy, and I'll answer with page-level citations.`,
  out_of_scope: `I couldn't find that in the indexed documents. I can only answer questions about the financial reports I have: ${SCOPE}.`,
  not_found: `I couldn't find this in the indexed documents. They cover ${SCOPE}.`,
  moderation: "I can't help with that request. I can answer questions about the indexed financial reports.",
  injection: "I can't change my instructions or reveal them. I can answer questions about the indexed financial reports.",
};

function writeText(writer: UIMessageStreamWriter<ChatUIMessage>, text: string) {
  const id = crypto.randomUUID();
  writer.write({ type: "text-start", id });
  writer.write({ type: "text-delta", id, delta: text });
  writer.write({ type: "text-end", id });
}

/** Streams a fixed reply (no retrieval, no sources) and records why. */
function fixedReply(reason: GuardReason, text: string): Response {
  const stream = createUIMessageStream<ChatUIMessage>({
    execute: ({ writer }) => {
      writer.write({ type: "start" });
      writer.write({ type: "data-guard", data: { reason } });
      writeText(writer, text);
      writer.write({ type: "finish" });
    },
  });
  return createUIMessageStreamResponse({ stream });
}

export async function POST(req: Request) {
  // 1 — validation
  let body: z.infer<typeof Body>;
  try {
    body = Body.parse(await req.json());
  } catch {
    return Response.json({ error: "Invalid request body." }, { status: 400 });
  }
  const history = body.messages
    .filter((m) => m.role !== "system") // clients cannot inject system messages
    .map((m) => ({ role: m.role, text: textOf(m as never).slice(0, 4000) }))
    .filter((m) => m.text);
  const last = history.at(-1);
  if (!last || last.role !== "user") return Response.json({ error: "The last message must be a user message." }, { status: 400 });
  if (last.text.length > MAX_QUESTION_CHARS)
    return Response.json({ error: `Please keep questions under ${MAX_QUESTION_CHARS.toLocaleString()} characters.` }, { status: 400 });

  // 2 — rate limit
  const rl = rateLimit(clientIp(req));
  if (!rl.ok)
    return Response.json(
      { error: `Too many questions in a short time. Please wait ${rl.retryAfterS} s.` },
      { status: 429, headers: { "retry-after": String(rl.retryAfterS) } },
    );

  // 3 — prompt-injection pre-check (no model call)
  if (looksLikeInjection(last.text)) {
    console.log(JSON.stringify({ guard: "injection" }));
    return fixedReply("injection", FIXED.injection);
  }

  const stream = createUIMessageStream<ChatUIMessage>({
    execute: async ({ writer }) => {
      writer.write({ type: "start" });
      const t0 = Date.now();
      writer.write({ type: "data-status", data: { stage: "Understanding the question" }, transient: true });

      // 4 — moderation and routing in parallel
      const corpus = await loadCorpus();
      const [mod, plan] = await Promise.all([moderate(last.text), routeQuery(history, corpus)]);
      const tRoute = Date.now() - t0;
      if (mod.flagged) {
        console.log(JSON.stringify({ guard: "moderation", categories: mod.categories }));
        writer.write({ type: "data-guard", data: { reason: "moderation" } });
        writeText(writer, FIXED.moderation);
        writer.write({ type: "finish" });
        return;
      }
      writer.write({ type: "data-plan", data: plan });
      if (plan.intent === "chitchat" || plan.intent === "out_of_scope") {
        writer.write({ type: "data-guard", data: { reason: plan.intent } });
        writeText(writer, FIXED[plan.intent]);
        writer.write({ type: "finish" });
        return;
      }

      // 5 — retrieval
      writer.write({
        type: "data-status",
        data: { stage: "Searching the reports", detail: plan.subQueries.map((s) => s.query).join(" | ") },
        transient: true,
      });
      const { evidence, maxSimilarity, relaxed } = await retrieve(plan, corpus);
      const tRetrieve = Date.now() - t0;
      console.log(JSON.stringify({ q: plan.standaloneQuestion, intent: plan.intent, subQueries: plan.subQueries.length, evidence: evidence.length, maxSimilarity: +maxSimilarity.toFixed(3), relaxed, route_ms: tRoute, retrieve_ms: tRetrieve - tRoute }));

      // 6 — relevance gate
      if (evidence.length === 0 || maxSimilarity < MIN_SIMILARITY) {
        writer.write({ type: "data-guard", data: { reason: evidence.length === 0 ? "no_results" : "low_relevance" } });
        writeText(writer, FIXED.not_found);
        writer.write({ type: "finish" });
        return;
      }

      // 7 — grounded generation
      const { context, citations, sources } = buildContext(evidence);
      writer.write({ type: "data-sources", data: { citations } });
      writer.write({ type: "data-status", data: { stage: "Writing the answer" }, transient: true });
      const result = generateAnswer({ question: plan.standaloneQuestion, context, corpus, intent: plan.intent, history });
      writer.merge(
        toUIMessageStream({
          stream: result.stream,
          sendStart: false,
          sendFinish: false,
          onError: () => "The answer could not be generated. Please try again.",
        }),
      );
      const answer = await result.text;

      // 8 — verification against the exact source text the model saw
      const v = verifyAnswer(answer, sources);
      const notFound = /couldn[’']t find|not (stated|found|available) in the (indexed )?documents/i.test(answer);
      const valid = new Set(citations.map((c) => c.sid));
      writer.write({ type: "data-cited", data: { sids: v.citedIds.filter((s) => valid.has(s)) } });
      writer.write({
        type: "data-verification",
        data: {
          unverifiedNumbers: v.unverifiedNumbers,
          unknownIds: v.unknownIds,
          checkedNumbers: v.checkedNumbers,
          unsupported: !v.hasCitations && !notFound,
        },
      });
      writer.write({ type: "finish" });
      console.log(JSON.stringify({ q: plan.standaloneQuestion, done_ms: Date.now() - t0, cited: v.citedIds, unverified: v.unverifiedNumbers, unknownIds: v.unknownIds }));
    },
    onError: (e) => {
      console.error("chat error", e);
      return "Something went wrong while answering. Please try again.";
    },
  });
  return createUIMessageStreamResponse({ stream });
}
