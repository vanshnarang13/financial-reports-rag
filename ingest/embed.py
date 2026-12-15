"""Batched OpenAI embeddings with a content-hash cache.

* The SAME model is used at query time (web/lib/rag), configured by
  OPENAI_EMBED_MODEL; dimension 1536 matches vector(1536) in the schema.
* Inputs are truncated to 8,000 tokens (model limit 8,191).
* Cache: .cache/embed/<model>/<sha256(text)[:2]>/<sha256>.npy → re-runs and
  re-chunking only pay for changed text.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from openai import OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from ingest.chunk import ENC, Child
from ingest.ocr.openai_vision import QuotaExhausted, _is_quota_error, _retryable

MAX_TOKENS = 8000
BATCH = 96


class Embedder:
    def __init__(self, api_key: str, model: str, dim: int, cache_dir: Path):
        self.client = OpenAI(api_key=api_key, timeout=120)
        self.model, self.dim = model, dim
        self.cache = cache_dir / "embed" / model
        self.tokens = 0

    def _path(self, text: str) -> Path:
        h = hashlib.sha256(text.encode()).hexdigest()
        return self.cache / h[:2] / f"{h}.npy"

    @retry(reraise=True, stop=stop_after_attempt(6), wait=wait_exponential(multiplier=2, min=2, max=60),
           retry=retry_if_exception(_retryable))
    def _call(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        self.tokens += resp.usage.total_tokens if resp.usage else 0
        return [d.embedding for d in resp.data]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        todo: list[int] = []
        for i, t in enumerate(texts):
            p = self._path(t)
            if p.exists():
                out[i] = np.load(p).tolist()
            else:
                todo.append(i)
        for b in range(0, len(todo), BATCH):
            idx = todo[b:b + BATCH]
            batch = [ENC.decode(ENC.encode(texts[i], disallowed_special=())[:MAX_TOKENS]) for i in idx]
            try:
                vecs = self._call(batch)
            except Exception as e:  # noqa: BLE001
                if _is_quota_error(e):
                    raise QuotaExhausted(str(e)[:200]) from e
                raise
            for i, v in zip(idx, vecs):
                if len(v) != self.dim:
                    raise ValueError(f"embedding dim {len(v)} != {self.dim}")
                p = self._path(texts[i])
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, np.asarray(v, dtype=np.float32))
                out[i] = v
        return out  # type: ignore[return-value]

    def embed_children(self, children: list[Child]) -> None:
        vecs = self.embed_texts([c.content for c in children])
        for c, v in zip(children, vecs):
            c.embedding = v
