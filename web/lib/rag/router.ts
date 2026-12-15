/**
 * Query router: one small-model call that
 *   1. rewrites a follow-up into a standalone question (conversation memory),
 *   2. classifies intent (financial / metadata / chitchat / out-of-scope / advice),
 *   3. produces 1–4 sub-queries with metadata filters. Comparisons ("FY23 vs
 *      FY24", "AGEL vs ReNew") become one sub-query per period/company, so each
 *      side gets its own retrieval budget instead of one side crowding out the other.
 * Filters are validated against the corpus afterwards, so a hallucinated
 * company slug or year can never silently empty the search.
 */
import "server-only";
import { createOpenAI } from "@ai-sdk/openai";
import { generateText, Output } from "ai";
import { z } from "zod";
import { env } from "../env";
import type { QueryPlan, SubQuery } from "../types";
import { describeCorpus, type CorpusDoc } from "./corpus";

const STATEMENTS = ["balance_sheet", "income_statement", "cash_flow", "equity_changes"] as const;

// Strict structured output: every field is required, "unknown" is null.
const PlanSchema = z.object({
  intent: z.enum(["financial_question", "metadata", "chitchat", "out_of_scope", "advice_request"]),
  standaloneQuestion: z.string(),
  subQueries: z
    .array(
      z.object({
        query: z.string(),
        companies: z.array(z.string()).nullable(),
        fiscalYears: z.array(z.string()).nullable(),
        fileName: z.string().nullable(),
        statementTypes: z.array(z.enum(STATEMENTS)).nullable(),
        consolidated: z.boolean().nullable(),
      }),
    )
    .max(4),
});

function systemPrompt(corpus: CorpusDoc[]): string {
  return `You route questions for a chatbot that answers ONLY from these indexed financial reports:
${describeCorpus(corpus)}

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
Never invent companies or years that are not in the list; use null instead.`;
}

/** Converts the chat history into a compact transcript for the router (last 6 turns). */
function transcript(history: { role: string; text: string }[]): string {
  return history
    .slice(-6)
    .map((m) => `${m.role.toUpperCase()}: ${m.text.slice(0, 1500)}`)
    .join("\n");
}

export async function routeQuery(history: { role: string; text: string }[], corpus: CorpusDoc[]): Promise<QueryPlan> {
  const openai = createOpenAI({ apiKey: env.openaiKey() });
  const { output } = await generateText({
    model: openai(env.routerModel()),
    output: Output.object({ schema: PlanSchema }),
    system: systemPrompt(corpus),
    prompt: `Conversation:\n${transcript(history)}\n\nRoute the LAST user message.`,
    ...(env.routerModel().startsWith("gpt-5")
      ? { providerOptions: { openai: { reasoningEffort: env.reasoningEffort() } } }
      : { temperature: 0 }),
    maxRetries: 2,
  });
  return sanitizePlan(output as QueryPlan, corpus);
}

/** Drops filters that do not exist in the corpus (keeps the search from returning nothing). */
export function sanitizePlan(plan: QueryPlan, corpus: CorpusDoc[]): QueryPlan {
  const slugs = new Set(corpus.map((d) => d.companySlug));
  const years = new Set(corpus.map((d) => d.fiscalYear));
  const files = new Map(corpus.map((d) => [d.fileName.toLowerCase(), d.fileName]));
  const fix = (s: SubQuery): SubQuery => {
    const companies = s.companies?.map((c) => c.toLowerCase()).filter((c) => slugs.has(c)) ?? null;
    // A year without its own report (e.g. FY17) is still in the next year's report as
    // the comparative column, so search that report instead of dropping the filter.
    const nextYear = (y: string) => {
      const m = y.match(/^FY(\d{2})$/);
      return m ? `FY${String(Number(m[1]) + 1).padStart(2, "0")}` : y;
    };
    const fiscalYears =
      s.fiscalYears
        ?.map((y) => y.toUpperCase().replace(/\s+/g, ""))
        .map((y) => (years.has(y) ? y : nextYear(y)))
        .filter((y) => years.has(y)) ?? null;
    const fileName = s.fileName ? (files.get(s.fileName.toLowerCase()) ?? null) : null;
    return {
      query: s.query.trim() || plan.standaloneQuestion,
      companies: companies?.length ? companies : null,
      fiscalYears: fiscalYears?.length ? fiscalYears : null,
      fileName,
      statementTypes: s.statementTypes?.length ? s.statementTypes : null,
      // Only statement tables carry a consolidated/standalone tag (narrative pages
      // have none), so the scope filter is applied only together with a statement
      // filter. Otherwise "consolidated: true" would silently drop every text page.
      consolidated: s.statementTypes?.length ? s.consolidated : null,
    };
  };
  let subQueries = plan.subQueries.map(fix);
  if (subQueries.length === 0 && (plan.intent === "financial_question" || plan.intent === "metadata" || plan.intent === "advice_request")) {
    subQueries = [fix({ query: plan.standaloneQuestion, companies: null, fiscalYears: null, fileName: null, statementTypes: null, consolidated: null })];
  }
  return { ...plan, subQueries };
}
