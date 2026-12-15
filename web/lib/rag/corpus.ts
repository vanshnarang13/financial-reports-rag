/**
 * Corpus catalogue: the documents that are indexed, loaded once from the
 * `documents` table and cached in memory (10 min). Used by the router (so it
 * only produces filters that exist) and to answer metadata questions.
 */
import "server-only";
import { supabase } from "../supabase";

export interface CorpusDoc {
  fileName: string;
  company: string;
  companySlug: string;
  fiscalYear: string;
  period: string | null;
  docKind: string | null;
  pageCount: number;
  summary: string | null;
  storageUrl: string | null;
}

let cache: { at: number; docs: CorpusDoc[] } | null = null;
const TTL_MS = 10 * 60 * 1000;

export async function loadCorpus(): Promise<CorpusDoc[]> {
  if (cache && Date.now() - cache.at < TTL_MS) return cache.docs;
  const { data, error } = await supabase()
    .from("documents")
    .select("file_name, company, company_slug, fiscal_year, period, doc_kind, page_count, summary, storage_url")
    .eq("status", "done")
    .order("file_name");
  if (error) throw new Error(`Could not load the document list: ${error.message}`);
  const docs = (data ?? []).map((d) => ({
    fileName: d.file_name,
    company: d.company,
    companySlug: d.company_slug,
    fiscalYear: d.fiscal_year,
    period: d.period,
    docKind: d.doc_kind,
    pageCount: d.page_count,
    summary: d.summary,
    storageUrl: d.storage_url,
  }));
  cache = { at: Date.now(), docs };
  return docs;
}

/** Compact listing for prompts: one line per company with its reports. */
export function describeCorpus(docs: CorpusDoc[]): string {
  const byCompany = new Map<string, CorpusDoc[]>();
  for (const d of docs) byCompany.set(d.companySlug, [...(byCompany.get(d.companySlug) ?? []), d]);
  return [...byCompany.entries()]
    .map(([slug, ds]) => {
      const files = ds
        .map((d) => `${d.fileName} (${d.fiscalYear}${d.period && d.period !== "FY" ? " " + d.period : ""}, ${d.docKind ?? "report"})`)
        .join("; ");
      return `- ${ds[0].company} [slug: ${slug}]: ${files}`;
    })
    .join("\n");
}
