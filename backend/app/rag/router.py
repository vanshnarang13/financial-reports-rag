"""
Query router: one small-model call that
  1. rewrites a follow-up into a standalone question (conversation memory),
  2. classifies intent (financial / metadata / chitchat / out-of-scope / advice),
  3. produces 1–4 sub-queries with metadata filters. Comparisons ("FY23 vs
     FY24", "AGEL vs ReNew") become one sub-query per period/company, so each
     side gets its own retrieval budget instead of one side crowding out the other.
Filters are validated against the corpus afterwards, so a hallucinated company
slug or year can never silently empty the search.
"""
from __future__ import annotations

import re

from ..config import settings
from ..llm import model_options, openai_client
from ..models import CorpusDoc, QueryPlan, SubQuery
from .corpus import describe_corpus

MAX_SUBQUERIES = 4


def system_prompt(corpus: list[CorpusDoc]) -> str:
    return f"""You route questions for a chatbot that answers ONLY from these indexed financial reports:
{describe_corpus(corpus)}

Return JSON:
- intent:
  * financial_question: anything answerable from the reports (financials, operations, ESG, governance, people, strategy, risks, projects).
  * metadata: about the documents themselves ("what company is X.pdf about?", "which reports do you have?", "how many pages…").
  * chitchat: greetings, thanks, "what can you do?".
  * advice_request: asks whether to buy/sell/hold/invest (we still give facts, no advice).
  * out_of_scope: unrelated to these companies/reports (weather, coding, recipes, companies NOT in the list, general knowledge).
  Any question about a listed company is financial_question or metadata — never out_of_scope — even if the period or topic may not be covered (retrieval will report "not found"). This includes their subsidiaries, joint ventures, associates, promoters, directors, auditors and projects (e.g. "Mundra Solar Energy Limited", "Adani Renewable Energy …", "ReNew Solar …"): use the parent company's slug.
- standaloneQuestion: the latest user question rewritten so it can be understood WITHOUT the conversation: name the company, metric, period and scope explicitly, resolving pronouns and ellipsis ("that", "it", "and FY23?", "same for ReNew"). Example: after a question about Adani Green's consolidated net profit in FY24, "And how did that compare with FY23?" → "How did Adani Green's consolidated net profit in FY24 compare with FY23?". If the question is already self-contained, keep it as is.
- subQueries (1–4; empty for chitchat/out_of_scope): search queries with filters.
  * query: keyword-rich search text using the reports' terminology (e.g. "profit for the year", "net cash generated from operating activities", "total liabilities", "revenue from operations").
  * companies: slugs from the list (agel/renew/waree…) or null if not specified.
  * fiscalYears: e.g. ["FY24"]. A date like "31 March 2017" or "as at 31.03.2018" means the fiscal year ending then (FY17, FY18). Indian fiscal years: FY24 = 1 Apr 2023 – 31 Mar 2024; "2023-24" = FY24; "year ended March 2024" = FY24. A bare calendar year like "2023" is ambiguous: use the FY ending in that year (FY23) unless context says otherwise. Use null if no period is mentioned.
  * fileName: only when the user names a file.
  * statementTypes: set ONLY for primary-statement line items: income_statement (revenue, total income, expenses, profit/loss, PAT, EPS, EBITDA from P&L), balance_sheet (assets, liabilities, equity, borrowings), cash_flow (operating/investing/financing cash flows), equity_changes. Otherwise null.
  * consolidated: only together with statementTypes. true if the user says consolidated or asks for a headline statement figure without saying standalone; false if they say standalone; null otherwise (capacity, operations, people, ESG…).
  * Comparisons across periods or companies: one subQuery per period/company. "Q2 vs Q3", "FY23 vs FY24", "AGEL vs ReNew" → 2 subQueries.
  * Trend questions ("from FY21 to FY24") → one subQuery listing all the years in fiscalYears.
  * Metadata about a named file: one subQuery with fileName set.
Never invent companies or years that are not in the list; use null instead."""


def transcript(history: list[dict[str, str]]) -> str:
    """The chat history as a compact transcript for the router (last 6 messages)."""
    return "\n".join(f"{m['role'].upper()}: {m['text'][:1500]}" for m in history[-6:])


async def route_query(history: list[dict[str, str]], corpus: list[CorpusDoc]) -> QueryPlan:
    model = settings().router_model
    res = await openai_client().responses.parse(
        model=model,
        instructions=system_prompt(corpus),
        input=f"Conversation:\n{transcript(history)}\n\nRoute the LAST user message.",
        text_format=QueryPlan,  # strict structured output: every field required, "unknown" = null
        **model_options(model),
    )
    plan = res.output_parsed
    if plan is None:
        raise RuntimeError("The router returned no plan")
    plan.subQueries = plan.subQueries[:MAX_SUBQUERIES]
    return sanitize_plan(plan, corpus)


def _next_year(y: str) -> str:
    m = re.fullmatch(r"FY(\d{2})", y)
    return f"FY{int(m.group(1)) + 1:02d}" if m else y


def sanitize_plan(plan: QueryPlan, corpus: list[CorpusDoc]) -> QueryPlan:
    """Drops filters that do not exist in the corpus (keeps the search from returning nothing)."""
    slugs = {d.companySlug for d in corpus}
    years = {d.fiscalYear for d in corpus}
    files = {d.fileName.lower(): d.fileName for d in corpus}

    def fix(s: SubQuery) -> SubQuery:
        companies = [c.lower() for c in s.companies if c.lower() in slugs] if s.companies is not None else None
        # A year without its own report (e.g. FY17) is still in the next year's report as
        # the comparative column, so search that report instead of dropping the filter.
        fiscal_years = None
        if s.fiscalYears is not None:
            norm = [re.sub(r"\s+", "", y.upper()) for y in s.fiscalYears]
            fiscal_years = [y for y in (y if y in years else _next_year(y) for y in norm) if y in years]
        return SubQuery(
            query=s.query.strip() or plan.standaloneQuestion,
            companies=companies or None,
            fiscalYears=fiscal_years or None,
            fileName=files.get(s.fileName.lower()) if s.fileName else None,
            statementTypes=s.statementTypes or None,
            # Only statement tables carry a consolidated/standalone tag (narrative pages
            # have none), so the scope filter is applied only together with a statement
            # filter. Otherwise "consolidated: true" would silently drop every text page.
            consolidated=s.consolidated if s.statementTypes else None,
        )

    sub_queries = [fix(s) for s in plan.subQueries]
    if not sub_queries and plan.intent in ("financial_question", "metadata", "advice_request"):
        sub_queries = [
            fix(SubQuery(query=plan.standaloneQuestion, companies=None, fiscalYears=None, fileName=None, statementTypes=None, consolidated=None))
        ]
    return plan.model_copy(update={"subQueries": sub_queries})
