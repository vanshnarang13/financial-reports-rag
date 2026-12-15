"""Supabase Storage uploads (page renders, image crops, source files).

Files are public-read so the chat UI can show a thumbnail / open the source
page; writes use the service-role key, which only exists locally.
Object paths are deterministic (<slug>/<file-stem>/<name>) and uploads use
upsert, so re-running ingestion overwrites instead of duplicating.
"""
from __future__ import annotations

import logging
import re

from supabase import Client, create_client
from tenacity import retry, stop_after_attempt, wait_exponential

from ingest.config import Settings

log = logging.getLogger(__name__)


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


class Storage:
    def __init__(self, s: Settings):
        self.bucket = s.storage_bucket
        self.client: Client = create_client(s.supabase_url, s.supabase_service_key)

    def object_path(self, slug: str | None, file_name: str, name: str) -> str:
        stem = file_name.rsplit(".", 1)[0]
        return f"{_safe(slug or 'misc')}/{_safe(stem)}/{_safe(name)}"

    @retry(reraise=True, stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    def upload(self, path: str, data: bytes, content_type: str) -> str:
        self.client.storage.from_(self.bucket).upload(
            path, data, {"content-type": content_type, "upsert": "true", "cache-control": "31536000"},
        )
        return self.public_url(path)

    def public_url(self, path: str) -> str:
        return self.client.storage.from_(self.bucket).get_public_url(path).rstrip("?")
