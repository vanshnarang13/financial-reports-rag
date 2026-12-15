"""Central configuration for the ingestion pipeline.

All secrets come from environment variables (loaded from `.env` at the repo
root); nothing sensitive is hard-coded. Import `settings` everywhere instead of
reading os.environ directly so configuration stays in one place.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")


def _req(name: str) -> str:
    """Return a required env var or raise a clear error."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name} (see .env.example)")
    return value


@dataclass(frozen=True)
class Settings:
    # OpenAI
    openai_api_key: str
    embed_model: str
    embed_dim: int
    describe_model: str
    ocr_model: str
    # Supabase
    db_url: str
    supabase_url: str
    supabase_service_key: str
    storage_bucket: str
    # Paths
    data_dir: Path
    cache_dir: Path


def load_settings() -> Settings:
    return Settings(
        openai_api_key=_req("OPENAI_API_KEY"),
        embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
        embed_dim=1536,  # must match vector(1536) in db/migrations/001_schema.sql
        describe_model=os.getenv("OPENAI_DESCRIBE_MODEL", "gpt-5.4-mini"),
        ocr_model=os.getenv("OPENAI_OCR_MODEL", "gpt-5.4-mini"),
        db_url=_req("SUPABASE_DB_URL"),
        # Accept the REST endpoint by mistake ('…supabase.co/rest/v1/') — clients need the bare project URL.
        supabase_url=_req("SUPABASE_URL").rstrip("/").removesuffix("/rest/v1"),
        supabase_service_key=_req("SUPABASE_SERVICE_ROLE_KEY"),
        storage_bucket=os.getenv("SUPABASE_STORAGE_BUCKET", "documents"),
        data_dir=REPO_ROOT / os.getenv("DATA_DIR", "Assessment_Data"),
        cache_dir=REPO_ROOT / ".cache",
    )
