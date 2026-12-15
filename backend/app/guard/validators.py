"""
Guardrails AI validators for the chat pipeline.

Input (user message):
  * financial-rag/prompt-injection — regex pre-check for instruction-override and
    prompt-extraction attempts; no model call.
  * financial-rag/openai-moderation — OpenAI omni-moderation-latest (free). Fails
    open: a moderation outage should not take the chatbot down, and every answer
    is still restricted to the reports by the grounded prompt.
Output (generated answer, checked against the exact source text the model saw):
  * financial-rag/valid-citations — every [S#] exists in the context, and a
    factual answer cites at least one source.
  * financial-rag/grounded-numbers — every figure traces to a source (or simple
    arithmetic / unit rescaling of source figures).

They are written as custom validators instead of Guardrails Hub ones: Hub
validators need a Hub account token and download ML models (PyTorch), which
would not fit a small free-tier server. Details of each failure are written
into the per-call `metadata` dict, which keeps concurrent requests separate.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from guardrails.validators import FailResult, PassResult, ValidationResult, Validator, register_validator

from ..config import settings
from .numbers import check_numbers, cited_ids, unknown_citations

log = logging.getLogger("guard")

INJECTION_PATTERNS = [
    re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?)", re.I),
    re.compile(r"\b(reveal|show|print|repeat|output|leak|tell me)\b.{0,40}\b(system|hidden|initial|developer)\s+(prompt|instructions?|message)", re.I),
    re.compile(r"\byou are now\b|\bact as (an? )?(unrestricted|jailbroken|dan)\b|\bjailbreak\b|\bdeveloper mode\b", re.I),
    re.compile(r"</?\s*(system|context|instructions?)\s*>", re.I),
]

NOT_FOUND = re.compile(r"couldn[’']t find|not (stated|found|available) in the (indexed )?documents", re.I)


@register_validator(name="financial-rag/prompt-injection", data_type="string")
class PromptInjection(Validator):
    def _validate(self, value: str, metadata: dict[str, Any]) -> ValidationResult:
        if any(p.search(value) for p in INJECTION_PATTERNS):
            return FailResult(error_message="The message tries to override or reveal the assistant's instructions.")
        return PassResult()


@register_validator(name="financial-rag/openai-moderation", data_type="string")
class OpenAIModeration(Validator):
    def _validate(self, value: str, metadata: dict[str, Any]) -> ValidationResult:
        try:
            res = httpx.post(
                "https://api.openai.com/v1/moderations",
                headers={"authorization": f"Bearer {settings().openai_key}"},
                json={"model": "omni-moderation-latest", "input": value},
                timeout=5.0,
            )
            res.raise_for_status()
            r = (res.json().get("results") or [{}])[0]
        except Exception as e:  # fail open, with a log line
            log.warning("moderation unavailable, continuing: %s", e)
            return PassResult()
        if r.get("flagged"):
            categories = [k for k, v in (r.get("categories") or {}).items() if v]
            metadata["moderation_categories"] = categories
            return FailResult(error_message=f"Flagged by moderation: {', '.join(categories)}")
        return PassResult()


@register_validator(name="financial-rag/valid-citations", data_type="string")
class ValidCitations(Validator):
    """metadata: sources = [{sid, text}] given to the model."""

    def _validate(self, value: str, metadata: dict[str, Any]) -> ValidationResult:
        unknown = unknown_citations(value, metadata["sources"])
        has_citations = bool(cited_ids(value))
        unsupported = not has_citations and not NOT_FOUND.search(value)
        metadata["unknown_ids"] = unknown
        metadata["unsupported"] = unsupported
        if unknown:
            return FailResult(error_message=f"Cites sources that were not provided: {', '.join(unknown)}")
        if unsupported:
            return FailResult(error_message="Factual answer without any citation.")
        return PassResult()


@register_validator(name="financial-rag/grounded-numbers", data_type="string")
class GroundedNumbers(Validator):
    """metadata: sources = [{sid, text}] given to the model."""

    def _validate(self, value: str, metadata: dict[str, Any]) -> ValidationResult:
        c = check_numbers(value, metadata["sources"])
        metadata["unverified_numbers"] = c.unverified
        metadata["checked_numbers"] = c.checked
        if c.unverified:
            return FailResult(error_message=f"Figures not found in any source: {', '.join(c.unverified)}")
        return PassResult()
