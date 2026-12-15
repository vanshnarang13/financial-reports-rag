/** Types of the data streamed by the Python backend (backend/app); must match its JSON. */
import type { UIMessage } from "ai";

export type StatementType = "balance_sheet" | "income_statement" | "cash_flow" | "equity_changes";

export type Intent =
  | "financial_question" // answer from the reports
  | "metadata" // "what company is X.pdf about?", "which reports do you have?"
  | "chitchat"
  | "out_of_scope"
  | "advice_request"; // buy/sell/hold: facts only + disclaimer

/** One retrieval request produced by the router (comparisons give several). */
export interface SubQuery {
  query: string;
  companies: string[] | null; // company_slug values
  fiscalYears: string[] | null; // e.g. ["FY24"]
  fileName: string | null;
  statementTypes: StatementType[] | null;
  consolidated: boolean | null; // null = not specified
}

export interface QueryPlan {
  intent: Intent;
  standaloneQuestion: string; // follow-up rewritten with the conversation context
  subQueries: SubQuery[];
}

/** Row returned by the `hybrid_search` RPC. */
export interface ChunkHit {
  id: number;
  document_id: string;
  parent_id: number;
  file_name: string;
  company_slug: string;
  fiscal_year: string;
  page_start: number;
  page_end: number;
  content: string;
  content_type: string;
  document_type: "text" | "ocr";
  section: string | null;
  statement_type: StatementType | null;
  is_consolidated: boolean | null;
  unit: string | null;
  similarity: number;
  score: number;
}

/** A retrieved parent (section / table / image / document summary): what the LLM reads. */
export interface Evidence {
  parentId: number;
  kind: "section" | "table" | "image" | "document";
  fileName: string;
  company: string;
  fiscalYear: string;
  pageStart: number;
  pageEnd: number;
  title: string | null;
  unit: string | null;
  statementType: StatementType | null;
  isConsolidated: boolean | null;
  documentType: "text" | "ocr";
  text: string; // full parent content, or the matched children if the parent is very long
  aiSummary: string | null; // GPT/template description (tables, images)
  similarity: number; // best child cosine similarity
  score: number; // fused score used for ranking
  sourceUrl: string | null; // PDF link, opened at the page
  imageUrl: string | null; // page render / image crop in Storage
  subQuery: number; // which sub-query found it
}

/** Citation sent to the UI: one per [S#] in the context. */
export interface Citation {
  sid: string; // "S1"
  fileName: string;
  company: string;
  fiscalYear: string;
  page: number;
  pageEnd: number;
  title: string | null;
  kind: Evidence["kind"];
  documentType: "text" | "ocr";
  unit: string | null;
  snippet: string;
  url: string | null;
  imageUrl: string | null;
}

/** Why a fixed reply was given instead of a retrieved answer. */
export type GuardReason = "moderation" | "injection" | "out_of_scope" | "chitchat" | "low_relevance" | "no_results";

/** UI message type: custom data parts streamed next to the answer text. */
export type ChatUIMessage = UIMessage<
  never,
  {
    status: { stage: string; detail?: string };
    sources: { citations: Citation[] };
    cited: { sids: string[] };
    verification: {
      unverifiedNumbers: string[]; // figures not found in any source
      unknownIds: string[]; // [S#] ids that were not in the context
      checkedNumbers: number;
      unsupported: boolean; // a factual answer without any citation
    };
    guard: { reason: GuardReason };
    plan: { intent: Intent; standaloneQuestion: string; subQueries: SubQuery[] };
  }
>;
