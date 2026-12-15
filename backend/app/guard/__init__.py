"""
Guards (Guardrails AI) used by /api/chat.

  injection_guard   → before any model call
  moderation_guard  → in parallel with the router call
  output_guard      → on the finished answer (citations + grounded numbers)

On failure nothing is raised (OnFailAction.NOOP): the API decides what to do —
a fixed refusal for input failures, a warning badge in the UI for output ones.
A fresh Guard is built per call: Guard keeps an unbounded in-memory history of
calls (including the user's text), which a long-running server must not keep.
Guardrails' usage telemetry is switched off (OTEL_SDK_DISABLED in config.py and
allow_metrics_collection=False here): no question or answer leaves our stack.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from ..config import settings  # noqa: F401  (sets OTEL_SDK_DISABLED before guardrails is imported)

os.environ.setdefault("GUARDRAILS_RUN_SYNC", "true")  # validators run in our worker thread, no nested event loop

from guardrails import Guard, OnFailAction  # noqa: E402

from .validators import GroundedNumbers, OpenAIModeration, PromptInjection, ValidCitations  # noqa: E402


def _guard(name: str, *validators) -> Guard:
    g = Guard(name=name).use_many(*validators)
    g.configure(allow_metrics_collection=False)
    return g


@dataclass
class InputCheck:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)


def check_injection(text: str) -> InputCheck:
    out = _guard("input-injection", PromptInjection(on_fail=OnFailAction.NOOP)).validate(text)
    return InputCheck(bool(out.validation_passed), [s.failure_reason or "" for s in out.validation_summaries])


def check_moderation(text: str) -> InputCheck:
    md: dict = {}
    out = _guard("input-moderation", OpenAIModeration(on_fail=OnFailAction.NOOP)).validate(text, metadata=md)
    return InputCheck(bool(out.validation_passed), [s.failure_reason or "" for s in out.validation_summaries], md.get("moderation_categories", []))


@dataclass
class OutputCheck:
    passed: bool
    citedIds: list[str]
    unknownIds: list[str]
    unverifiedNumbers: list[str]
    checkedNumbers: int
    unsupported: bool
    reasons: list[str]


def check_output(answer: str, sources: list[dict[str, str]]) -> OutputCheck:
    from .numbers import cited_ids

    md: dict = {"sources": sources}
    out = _guard(
        "output-grounding", ValidCitations(on_fail=OnFailAction.NOOP), GroundedNumbers(on_fail=OnFailAction.NOOP)
    ).validate(answer, metadata=md)
    return OutputCheck(
        passed=bool(out.validation_passed),
        citedIds=cited_ids(answer),
        unknownIds=md.get("unknown_ids", []),
        unverifiedNumbers=md.get("unverified_numbers", []),
        checkedNumbers=md.get("checked_numbers", 0),
        unsupported=md.get("unsupported", False),
        reasons=[s.failure_reason or "" for s in out.validation_summaries],
    )
