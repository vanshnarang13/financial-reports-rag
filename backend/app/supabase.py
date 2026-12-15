"""
Supabase access over its REST API (PostgREST) with the *publishable (anon)* key:
RLS allows read-only `select` on documents/pages/parents/chunks and `execute`
on hybrid_search. No database password is needed on the server.
"""
from __future__ import annotations

from typing import Any

import httpx

from .config import settings

_client: httpx.AsyncClient | None = None


class SupabaseError(RuntimeError):
    pass


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        s = settings()
        _client = httpx.AsyncClient(
            base_url=f"{s.supabase_url}/rest/v1",
            headers={"apikey": s.supabase_anon_key, "authorization": f"Bearer {s.supabase_anon_key}"},
            timeout=httpx.Timeout(20.0, connect=10.0),
        )
    return _client


def _check(res: httpx.Response) -> Any:
    if res.status_code >= 400:
        try:
            msg = res.json().get("message") or res.text
        except ValueError:
            msg = res.text
        raise SupabaseError(msg[:300])
    return res.json()


async def rpc(fn: str, args: dict[str, Any]) -> Any:
    return _check(await client().post(f"/rpc/{fn}", json=args))


async def select(table: str, params: dict[str, str]) -> list[dict[str, Any]]:
    return _check(await client().get(f"/{table}", params=params))


async def aclose() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
