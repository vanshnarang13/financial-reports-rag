"""
Server-sent events in the AI SDK "UI message stream" protocol (v1), which the
Next.js chat UI's useChat() reads:

  data: {"type":"start","messageId":"…"}
  data: {"type":"data-plan","data":{…}}          custom data parts (data-status is transient)
  data: {"type":"text-start","id":"…"} / text-delta / text-end
  data: {"type":"finish"}
  data: [DONE]
"""
from __future__ import annotations

import json
import secrets
import uuid
from typing import Any

HEADERS = {
    "cache-control": "no-cache",
    "connection": "keep-alive",
    "x-accel-buffering": "no",
    "x-vercel-ai-ui-message-stream": "v1",
}
MEDIA_TYPE = "text/event-stream"
DONE = "data: [DONE]\n\n"


def sse(chunk: dict[str, Any]) -> str:
    return f"data: {json.dumps(chunk, ensure_ascii=False, separators=(',', ':'))}\n\n"


def start() -> str:
    return sse({"type": "start", "messageId": secrets.token_urlsafe(12)})


def data(name: str, payload: Any, transient: bool = False) -> str:
    chunk: dict[str, Any] = {"type": f"data-{name}", "data": payload}
    if transient:
        chunk["transient"] = True
    return sse(chunk)


def text(content: str) -> list[str]:
    """A whole text block (fixed replies)."""
    tid = str(uuid.uuid4())
    return [
        sse({"type": "text-start", "id": tid}),
        sse({"type": "text-delta", "id": tid, "delta": content}),
        sse({"type": "text-end", "id": tid}),
    ]


def error(message: str) -> str:
    return sse({"type": "error", "errorText": message})


def finish() -> list[str]:
    return [sse({"type": "finish"}), DONE]
