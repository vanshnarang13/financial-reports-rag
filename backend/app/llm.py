"""Shared OpenAI client and model options."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from openai import AsyncOpenAI

from .config import settings


@lru_cache
def openai_client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=settings().openai_key, max_retries=2)


def model_options(model: str) -> dict[str, Any]:
    """gpt-5 family: reasoning effort (default "none"); older models: temperature 0."""
    if model.startswith("gpt-5"):
        return {"reasoning": {"effort": settings().reasoning_effort}}
    return {"temperature": 0}
