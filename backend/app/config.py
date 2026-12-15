"""
Server configuration from environment variables: `backend/.env` locally, the
host's environment settings (Render / Railway) in production.

Secrets used: OpenAI key, Supabase *publishable (anon)* key (read-only through
RLS), optional Cohere key. The Supabase service-role key and database password
are used only by local ingestion and must never be set here.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Guardrails AI sends usage telemetry to its own server by default. Questions and
# answers must not leave our stack, so OpenTelemetry is disabled before
# guardrails is imported (see app/guard/__init__.py for the second switch).
os.environ.setdefault("OTEL_SDK_DISABLED", "true")


def _required(name: str) -> str:
    v = (os.environ.get(name) or "").strip()
    if not v:
        raise RuntimeError(f"Missing environment variable {name}")
    return v


def _opt(name: str, default: str) -> str:
    return (os.environ.get(name) or "").strip() or default


class Settings:
    @property
    def openai_key(self) -> str:
        return _required("OPENAI_API_KEY")

    embed_model = property(lambda self: _opt("OPENAI_EMBED_MODEL", "text-embedding-3-small"))
    chat_model = property(lambda self: _opt("OPENAI_CHAT_MODEL", "gpt-5.4-mini"))
    router_model = property(lambda self: _opt("OPENAI_ROUTER_MODEL", "gpt-5.4-mini"))
    # gpt-5 family only: "none" = no hidden reasoning (fastest; routing and grounded extraction don't need it)
    reasoning_effort = property(lambda self: _opt("OPENAI_REASONING_EFFORT", "none"))

    @property
    def supabase_url(self) -> str:
        url = _required("SUPABASE_URL").rstrip("/")
        return url.removesuffix("/rest/v1")

    supabase_anon_key = property(lambda self: _required("SUPABASE_ANON_KEY"))
    cohere_key = property(lambda self: (os.environ.get("COHERE_API_KEY") or "").strip())
    cohere_model = property(lambda self: _opt("COHERE_RERANK_MODEL", "rerank-v3.5"))
    rerank_default = property(lambda self: os.environ.get("RERANK") == "1")
    eval_api = property(lambda self: os.environ.get("ENABLE_EVAL_API") == "1")
    rate_limit_per_minute = property(lambda self: int(_opt("RATE_LIMIT_PER_MINUTE", "12")))
    # Similarity floor for the relevance gate (see app/main.py).
    min_similarity = property(lambda self: float(_opt("RELEVANCE_MIN_SIMILARITY", "0.22")))
    # Browser origins allowed to call the API (comma-separated), e.g. the Vercel URL.
    allowed_origins = property(
        lambda self: [o.strip().rstrip("/") for o in _opt("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
    )


@lru_cache
def settings() -> Settings:
    return Settings()
