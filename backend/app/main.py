"""
FastAPI query backend for the financial-reports chatbot.

POST /api/chat — guarded RAG pipeline, streamed with the AI SDK UI message protocol:
  1 validate (pydantic, sizes)                      → 400
  2 rate limit (per IP)                             → 429
  3 prompt-injection guard (Guardrails AI)          → fixed refusal, no model call
  4 moderation guard ∥ router (rewrite + intent + filters), in parallel
       flagged → refusal · chitchat / out_of_scope → fixed reply
  5 retrieve (hybrid search per sub-query, parent expansion)
  6 relevance gate (no evidence / similarity below floor) → "not found"
  7 grounded generation with [S#] citations (streamed)
  8 output guard (Guardrails AI): unknown citations, figures not traceable to a
    source, uncited factual answers → warning badge in the UI
Data parts: data-plan, data-sources, data-cited, data-verification, data-guard;
data-status is transient (progress only).

POST /api/eval/retrieve — evaluation only (ENABLE_EVAL_API=1, never in production).
GET  /health
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import stream, supabase
from .config import settings
from .guard import check_injection, check_moderation, check_output
from .guard.ratelimit import client_ip, rate_limit
from .models import QueryPlan
from .rag.context import build_context
from .rag.corpus import load_corpus
from .rag.generate import stream_answer
from .rag.retrieve import RetrieveOptions, retrieve
from .rag.router import route_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")

MAX_QUESTION_CHARS = 2000
MAX_MESSAGES = 40  # most recent messages kept from a request
SCOPE = "Adani Green Energy (FY18–FY25 annual reports and the Q4 FY25 results), ReNew Energy Global (FY22–FY24) and Waaree Energies (FY23–FY24)"
FIXED = {
    "chitchat": f"Hi! I answer questions about the indexed financial reports: {SCOPE}. Ask about revenue, profit, cash flow, balance-sheet items, operations or strategy, and I'll answer with page-level citations.",
    "out_of_scope": f"I couldn't find that in the indexed documents. I can only answer questions about the financial reports I have: {SCOPE}.",
    "not_found": f"I couldn't find this in the indexed documents. They cover {SCOPE}.",
    "moderation": "I can't help with that request. I can answer questions about the indexed financial reports.",
    "injection": "I can't change my instructions or reveal them. I can answer questions about the indexed financial reports.",
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    await supabase.aclose()


app = FastAPI(title="Financial reports RAG API", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings().allowed_origins,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["content-type"],
    max_age=600,
)


def jlog(**kw: Any) -> None:
    log.info(json.dumps(kw, ensure_ascii=False))


# ---------- request models ----------
class UIPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str


class UIMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["user", "assistant", "system"]
    parts: list[UIPart] = Field(max_length=200)


class ChatBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    messages: list[UIMessage] = Field(min_length=1, max_length=MAX_MESSAGES)


def text_of(m: UIMessage) -> str:
    """Plain text of a UI message (text parts only)."""
    return "".join(
        p.text for p in m.parts if p.type == "text" and isinstance(getattr(p, "text", None), str)  # type: ignore[attr-defined]
    ).strip()


def fixed_reply(reason: str, text: str) -> StreamingResponse:
    """Streams a fixed reply (no retrieval, no sources) and records why."""
    chunks = [stream.start(), stream.data("guard", {"reason": reason}), *stream.text(text), *stream.finish()]
    return StreamingResponse(iter(chunks), media_type=stream.MEDIA_TYPE, headers=stream.HEADERS)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(req: Request):
    # 1 — validation
    try:
        raw = await req.json()
        # Long chats: keep only the most recent messages instead of rejecting the
        # request. The models only ever see the last few turns anyway.
        if isinstance(raw, dict) and isinstance(raw.get("messages"), list):
            raw["messages"] = raw["messages"][-MAX_MESSAGES:]
        body = ChatBody.model_validate(raw)
    except (ValidationError, ValueError):
        return JSONResponse({"error": "Invalid request body."}, status_code=400)
    history = [
        {"role": m.role, "text": text_of(m)[:4000]}
        for m in body.messages
        if m.role != "system"  # clients cannot inject system messages
    ]
    history = [m for m in history if m["text"]]
    if not history or history[-1]["role"] != "user":
        return JSONResponse({"error": "The last message must be a user message."}, status_code=400)
    question = history[-1]["text"]
    if len(question) > MAX_QUESTION_CHARS:
        return JSONResponse({"error": f"Please keep questions under {MAX_QUESTION_CHARS:,} characters."}, status_code=400)

    # 2 — rate limit
    ok, retry_after = rate_limit(client_ip(req))
    if not ok:
        return JSONResponse(
            {"error": f"Too many questions in a short time. Please wait {retry_after} s."},
            status_code=429,
            headers={"retry-after": str(retry_after)},
        )

    # 3 — prompt-injection guard (no model call)
    if not check_injection(question).passed:
        jlog(guard="injection")
        return fixed_reply("injection", FIXED["injection"])

    return StreamingResponse(answer_stream(history, question), media_type=stream.MEDIA_TYPE, headers=stream.HEADERS)


async def answer_stream(history: list[dict[str, str]], question: str) -> AsyncIterator[str]:
    yield stream.start()
    t0 = time.monotonic()
    ms = lambda: int((time.monotonic() - t0) * 1000)  # noqa: E731
    try:
        yield stream.data("status", {"stage": "Understanding the question"}, transient=True)

        # 4 — moderation and routing in parallel
        corpus = await load_corpus()
        mod, plan = await asyncio.gather(asyncio.to_thread(check_moderation, question), route_query(history, corpus))
        t_route = ms()
        if not mod.passed:
            jlog(guard="moderation", categories=mod.categories)
            yield stream.data("guard", {"reason": "moderation"})
            for c in stream.text(FIXED["moderation"]):
                yield c
            for c in stream.finish():
                yield c
            return
        yield stream.data("plan", plan.model_dump())
        if plan.intent in ("chitchat", "out_of_scope"):
            yield stream.data("guard", {"reason": plan.intent})
            for c in [*stream.text(FIXED[plan.intent]), *stream.finish()]:
                yield c
            return

        # 5 — retrieval
        yield stream.data(
            "status", {"stage": "Searching the reports", "detail": " | ".join(s.query for s in plan.subQueries)}, transient=True
        )
        r = await retrieve(plan, corpus)
        t_retrieve = ms()
        jlog(
            q=plan.standaloneQuestion, intent=plan.intent, subQueries=len(plan.subQueries), evidence=len(r.evidence),
            maxSimilarity=round(r.maxSimilarity, 3), relaxed=r.relaxed, route_ms=t_route, retrieve_ms=t_retrieve - t_route,
        )

        # 6 — relevance gate. Floor calibrated on the corpus: answerable questions scored
        # 0.26–0.59, clearly unrelated ones 0.10–0.20. Similarity can't separate "right
        # topic, wrong company" (Innovate Inc. scored 0.48): the router and output guard
        # handle that; this is only the last safety net.
        if not r.evidence or r.maxSimilarity < settings().min_similarity:
            yield stream.data("guard", {"reason": "no_results" if not r.evidence else "low_relevance"})
            for c in [*stream.text(FIXED["not_found"]), *stream.finish()]:
                yield c
            return

        # 7 — grounded generation (streamed)
        context, citations, sources = build_context(r.evidence)
        yield stream.data("sources", {"citations": citations})
        yield stream.data("status", {"stage": "Writing the answer"}, transient=True)
        yield stream.sse({"type": "start-step"})
        tid = "txt-0"
        yield stream.sse({"type": "text-start", "id": tid})
        parts: list[str] = []
        try:
            async for delta in stream_answer(
                question=plan.standaloneQuestion, context=context, corpus=corpus, intent=plan.intent, history=history
            ):
                parts.append(delta)
                yield stream.sse({"type": "text-delta", "id": tid, "delta": delta})
        except Exception as e:  # noqa: BLE001
            log.exception("generation failed: %s", e)
            yield stream.sse({"type": "text-end", "id": tid})
            yield stream.error("The answer could not be generated. Please try again.")
            for c in stream.finish():
                yield c
            return
        yield stream.sse({"type": "text-end", "id": tid})
        yield stream.sse({"type": "finish-step"})
        answer = "".join(parts)

        # 8 — output guard against the exact source text the model saw
        v = await asyncio.to_thread(check_output, answer, sources)
        valid = {c["sid"] for c in citations}
        yield stream.data("cited", {"sids": [s for s in v.citedIds if s in valid]})
        yield stream.data(
            "verification",
            {
                "unverifiedNumbers": v.unverifiedNumbers,
                "unknownIds": v.unknownIds,
                "checkedNumbers": v.checkedNumbers,
                "unsupported": v.unsupported,
            },
        )
        for c in stream.finish():
            yield c
        jlog(q=plan.standaloneQuestion, done_ms=ms(), cited=v.citedIds, unverified=v.unverifiedNumbers, unknownIds=v.unknownIds)
    except Exception as e:  # noqa: BLE001
        log.exception("chat error: %s", e)
        yield stream.error("Something went wrong while answering. Please try again.")
        for c in stream.finish():
            yield c


# ---------- evaluation endpoint ----------
class EvalBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    plan: Optional[QueryPlan] = None  # reuse a routed plan, so settings are compared on identical sub-queries
    options: Optional[dict[str, Any]] = None


@app.post("/api/eval/retrieve")
async def eval_retrieve(req: Request):
    """Same router + retrieval as /api/chat, returning ranked parent ids for
    eval/run_retrieval_eval.py. 404 unless ENABLE_EVAL_API=1 (local only)."""
    if not settings().eval_api:
        return PlainTextResponse("Not found", status_code=404)
    try:
        body = EvalBody.model_validate(await req.json())
        opts = RetrieveOptions(**(body.options or {}))
    except (ValidationError, ValueError) as e:
        return JSONResponse({"error": str(e)[:500]}, status_code=400)
    corpus = await load_corpus()
    t0 = time.monotonic()
    plan = body.plan or await route_query([{"role": "user", "text": body.question}], corpus)
    t_route = int((time.monotonic() - t0) * 1000)
    r = await retrieve(plan, corpus, opts)
    return {
        "plan": plan.model_dump(),
        "route_ms": t_route,
        "retrieve_ms": int((time.monotonic() - t0) * 1000) - t_route,
        "reranked": r.reranked,
        "candidates": r.candidates,
        "maxSimilarity": r.maxSimilarity,
        "evidence": [
            {"parentId": e.parentId, "fileName": e.fileName, "pageStart": e.pageStart, "pageEnd": e.pageEnd, "kind": e.kind, "subQuery": e.subQuery}
            for e in r.evidence
        ],
    }
