"""
Per-IP rate limit (sliding window, in memory, per server process). IPs are only
held in memory, never stored. For several instances, swap in a shared store
(e.g. Redis) with the same interface.
"""
from __future__ import annotations

import math
import time

from fastapi import Request

from ..config import settings

WINDOW_S = 60.0
_hits: dict[str, list[float]] = {}


def rate_limit(ip: str) -> tuple[bool, int]:
    """Returns (allowed, retry_after_seconds)."""
    now = time.monotonic()
    recent = [t for t in _hits.get(ip, []) if now - t < WINDOW_S]
    if len(recent) >= settings().rate_limit_per_minute:
        _hits[ip] = recent
        return False, math.ceil(WINDOW_S - (now - recent[0]))
    recent.append(now)
    _hits[ip] = recent
    if len(_hits) > 5000:
        for k in [k for k, v in _hits.items() if now - v[-1] > WINDOW_S]:
            del _hits[k]
    return True, 0


def client_ip(req: Request) -> str:
    fwd = req.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return req.headers.get("x-real-ip") or (req.client.host if req.client else "local")
