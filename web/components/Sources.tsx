"use client";
/**
 * Source cards for one answer: only the sources the answer actually cited.
 * Each card links to the PDF opened at the cited page, and shows badges for
 * tables, OCR-extracted pages and document summaries.
 */
import type { Citation } from "@/lib/types";

const KIND_LABEL: Record<Citation["kind"], string> = {
  table: "Table",
  section: "Text",
  image: "Image / chart",
  document: "Document summary",
};

function Badge({ children, tone }: { children: React.ReactNode; tone: "slate" | "amber" | "indigo" }) {
  const tones = {
    slate: "bg-slate-100 text-slate-600 ring-slate-200",
    amber: "bg-amber-50 text-amber-800 ring-amber-200",
    indigo: "bg-indigo-50 text-indigo-700 ring-indigo-200",
  };
  return <span className={`rounded px-1.5 py-px text-[11px] font-medium ring-1 ${tones[tone]}`}>{children}</span>;
}

export function Sources({
  messageId,
  citations,
  highlighted,
}: {
  messageId: string;
  citations: Citation[];
  highlighted: string | null;
}) {
  if (citations.length === 0) return null;
  return (
    <div className="mt-4">
      <div className="mb-2 text-xs font-semibold tracking-wide text-slate-500 uppercase">Sources</div>
      <div className="grid gap-2 sm:grid-cols-2">
        {citations.map((c) => {
          const pages = c.pageEnd > c.page ? `pp. ${c.page}–${c.pageEnd}` : `p. ${c.page}`;
          return (
            <div
              key={c.sid}
              id={`src-${messageId}-${c.sid}`}
              className={`rounded-lg border bg-white p-3 text-sm transition ${
                highlighted === c.sid ? "border-indigo-400 ring-2 ring-indigo-200" : "border-slate-200"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="rounded bg-indigo-600 px-1.5 py-px text-[11px] font-bold text-white">{c.sid}</span>
                    <span className="truncate font-medium text-slate-900" title={c.fileName}>
                      {c.fileName}
                    </span>
                  </div>
                  <div className="mt-0.5 text-xs text-slate-500">
                    {c.company} · {c.fiscalYear} · {pages}
                  </div>
                </div>
                {c.url && (
                  <a
                    href={c.url}
                    target="_blank"
                    rel="noreferrer"
                    className="shrink-0 rounded-md px-2 py-1 text-xs font-medium text-indigo-700 ring-1 ring-indigo-200 hover:bg-indigo-50"
                  >
                    Open {pages} ↗
                  </a>
                )}
              </div>
              {c.title && <div className="mt-2 line-clamp-1 text-xs font-medium text-slate-700">{c.title}</div>}
              <div className="mt-1 line-clamp-3 text-xs leading-relaxed text-slate-600">{c.snippet}</div>
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <Badge tone="slate">{KIND_LABEL[c.kind]}</Badge>
                {c.unit && <Badge tone="slate">{c.unit}</Badge>}
                {c.documentType === "ocr" && <Badge tone="amber">OCR · scanned page</Badge>}
                {c.kind === "document" && <Badge tone="indigo">AI-generated summary</Badge>}
              </div>
              {c.imageUrl && (
                <a href={c.imageUrl} target="_blank" rel="noreferrer" className="mt-2 block">
                  {/* eslint-disable-next-line @next/next/no-img-element -- remote Storage image, no optimisation needed */}
                  <img src={c.imageUrl} alt={`Page image for ${c.fileName} ${pages}`} loading="lazy" className="max-h-40 rounded border border-slate-200 object-contain" />
                </a>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
