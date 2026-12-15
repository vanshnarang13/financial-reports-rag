"""
Cohere Rerank (rerank-v3.5), optional (RERANK=1). A cross-encoder reads the
question and each candidate together. Off by default: on the golden set it did
not beat embedding question + keywords (see task_updates.md, Task 7a).
"""
from __future__ import annotations

from dataclasses import dataclass

import httpx

from ..config import settings

MAX_DOC_CHARS = 6000  # rerank-v3.5 reads up to 4,096 tokens per document; longer ones are truncated


@dataclass
class RerankCandidate:
    key: str
    text: str  # header line + parent text (or its matched pieces)


def rerank_available() -> bool:
    return bool(settings().cohere_key)


async def rerank(query: str, cands: list[RerankCandidate], top_n: int) -> list[tuple[str, float]]:
    """Returns (key, relevance score 0–1), best first."""
    s = settings()
    async with httpx.AsyncClient(timeout=8.0) as c:
        res = await c.post(
            "https://api.cohere.com/v2/rerank",
            headers={"authorization": f"Bearer {s.cohere_key}"},
            json={
                "model": s.cohere_model,
                "query": query,
                "documents": [x.text[:MAX_DOC_CHARS] for x in cands],
                "top_n": min(top_n, len(cands)),
            },
        )
    if res.status_code >= 400:
        raise RuntimeError(f"Cohere rerank HTTP {res.status_code}: {res.text[:200]}")
    return [(cands[r["index"]].key, r["relevance_score"]) for r in res.json()["results"]]
