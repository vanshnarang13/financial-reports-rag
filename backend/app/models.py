"""Shared types for the query side (router → retrieval → context → answer).

Field names are camelCase where they are sent to the chat UI, so the JSON
matches web/lib/types.ts exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel

StatementType = Literal["balance_sheet", "income_statement", "cash_flow", "equity_changes"]
Intent = Literal["financial_question", "metadata", "chitchat", "out_of_scope", "advice_request"]
GuardReason = Literal["moderation", "injection", "out_of_scope", "chitchat", "low_relevance", "no_results"]


class SubQuery(BaseModel):
    """One retrieval request produced by the router (comparisons give several)."""

    query: str
    companies: Optional[list[str]]  # company_slug values
    fiscalYears: Optional[list[str]]  # e.g. ["FY24"]
    fileName: Optional[str]
    statementTypes: Optional[list[StatementType]]
    consolidated: Optional[bool]  # None = not specified


class QueryPlan(BaseModel):
    intent: Intent
    standaloneQuestion: str  # follow-up rewritten with the conversation context
    subQueries: list[SubQuery]


@dataclass
class CorpusDoc:
    fileName: str
    company: str
    companySlug: str
    fiscalYear: str
    period: Optional[str]
    docKind: Optional[str]
    pageCount: int
    summary: Optional[str]
    storageUrl: Optional[str]


@dataclass
class Evidence:
    """A retrieved parent (section / table / image / document summary): what the LLM reads."""

    parentId: int
    kind: str  # section | table | image | document
    fileName: str
    company: str
    fiscalYear: str
    pageStart: int
    pageEnd: int
    title: Optional[str]
    unit: Optional[str]
    statementType: Optional[str]
    isConsolidated: Optional[bool]
    documentType: str  # text | ocr
    text: str  # full parent content, or the matched children if the parent is very long
    aiSummary: Optional[str]  # GPT/template description (tables, images)
    similarity: float  # best child cosine similarity
    score: float  # fused score used for ranking
    sourceUrl: Optional[str]  # PDF link, opened at the page
    imageUrl: Optional[str]  # page render / image crop in Storage
    subQuery: int  # which sub-query found it


@dataclass
class RetrievalResult:
    evidence: list[Evidence] = field(default_factory=list)
    maxSimilarity: float = 0.0
    relaxed: list[str] = field(default_factory=list)
    reranked: bool = False
    candidates: int = 0  # parents considered before the final cut
