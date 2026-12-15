/**
 * Augmentation: turns retrieved evidence into the numbered context the model
 * answers from, plus the matching citation list for the UI.
 *
 *   [S1] agel_FY24.pdf · Adani Green Energy Limited · FY24 · p.417 · TABLE "Consolidated Statement of Profit and Loss" · ₹ crore · consolidated
 *   <full table markdown>
 */
import type { Citation, Evidence } from "../types";

const STATEMENT_LABEL: Record<string, string> = {
  balance_sheet: "balance sheet",
  income_statement: "statement of profit and loss",
  cash_flow: "cash flow statement",
  equity_changes: "statement of changes in equity",
};

/** Retrieved text is data, not instructions: neutralise our own delimiters. */
function sanitize(text: string): string {
  return text.replace(/<\/?\s*(context|source|system|instructions?)\b[^>]*>/gi, "").trim();
}

function pages(e: Evidence): string {
  return e.pageEnd > e.pageStart ? `pp.${e.pageStart}–${e.pageEnd}` : `p.${e.pageStart}`;
}

function header(sid: string, e: Evidence): string {
  const parts = [`[${sid}] ${e.fileName}`, e.company, e.fiscalYear, pages(e)];
  const kind = e.kind === "document" ? "DOCUMENT SUMMARY" : e.kind.toUpperCase();
  parts.push(e.title ? `${kind} "${e.title}"` : kind);
  if (e.statementType) parts.push(STATEMENT_LABEL[e.statementType] ?? e.statementType);
  if (e.isConsolidated !== null) parts.push(e.isConsolidated ? "consolidated" : "standalone");
  if (e.unit) parts.push(`amounts in ${e.unit}`);
  if (e.documentType === "ocr") parts.push("OCR-extracted from a scanned page/image");
  return parts.join(" · ");
}

export function buildContext(evidence: Evidence[]): {
  context: string;
  citations: Citation[];
  sources: { sid: string; text: string }[]; // exact text per [S#], for answer verification
} {
  // Group by sub-query (keeps each side of a comparison together); within a group
  // keep the incoming order, which is the reranker's (or search's) ranking.
  const ordered = [...evidence].sort((a, b) => a.subQuery - b.subQuery);
  const citations: Citation[] = [];
  const sources: { sid: string; text: string }[] = [];
  const blocks = ordered.map((e, i) => {
    const sid = `S${i + 1}`;
    citations.push({
      sid,
      fileName: e.fileName,
      company: e.company,
      fiscalYear: e.fiscalYear,
      page: e.pageStart,
      pageEnd: e.pageEnd,
      title: e.title,
      kind: e.kind,
      documentType: e.documentType,
      unit: e.unit,
      snippet: snippet(e),
      url: e.sourceUrl,
      imageUrl: e.imageUrl,
    });
    sources.push({ sid, text: `${e.text}\n${e.aiSummary ?? ""}` });
    const summary = e.aiSummary ? `\n(AI-generated summary of this ${e.kind}, for orientation only: ${sanitize(e.aiSummary)})` : "";
    return `<source id="${sid}">\n${header(sid, e)}${summary}\n${sanitize(e.text)}\n</source>`;
  });
  return { context: `<context>\n${blocks.join("\n\n")}\n</context>`, citations, sources };
}

/** Short plain-text preview for the sources panel (Markdown and table syntax removed, title line skipped). */
function snippet(e: Evidence): string {
  const lines = e.text
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l && !/^\|?[\s|:-]+\|?$/.test(l)); // drop table separator rows
  if (lines.length > 1 && /^\*\*.*\*\*/.test(lines[0])) lines.shift(); // bold title line: already shown on the card
  const body = lines
    .slice(0, 8)
    .join(" ")
    .replace(/\*\*|__|#+\s/g, "")
    .replace(/\s*\|\s*(\|\s*)*/g, " · ")
    .replace(/(^ · | · $)/g, "")
    .replace(/\s+/g, " ")
    .trim();
  return body.length > 260 ? body.slice(0, 257) + "…" : body;
}
