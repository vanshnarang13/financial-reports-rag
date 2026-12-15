"use client";
/**
 * One chat message. Assistant messages show: the answer (with citation chips),
 * a verification warning when a figure or citation could not be traced to a
 * source, the cited source cards and a "How I searched" disclosure.
 */
import { useState } from "react";
import type { ChatUIMessage, Citation } from "@/lib/types";
import { Markdown } from "./Markdown";
import { Sources } from "./Sources";

type Part = ChatUIMessage["parts"][number];
type DataOf<T extends string> = Extract<Part, { type: T }> extends { data: infer D } ? D : never;

function dataPart<T extends Part["type"]>(m: ChatUIMessage, type: T): DataOf<T> | undefined {
  const p = m.parts.findLast((x) => x.type === type) as { data?: DataOf<T> } | undefined;
  return p?.data;
}

const FILTER_LABEL: Record<string, string> = {
  income_statement: "P&L",
  balance_sheet: "balance sheet",
  cash_flow: "cash flow",
  equity_changes: "equity",
};

export function Message({ message, streaming }: { message: ChatUIMessage; streaming: boolean }) {
  const [highlighted, setHighlighted] = useState<string | null>(null);
  const text = message.parts
    .filter((p) => p.type === "text")
    .map((p) => (p as { text: string }).text)
    .join("");

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-indigo-600 px-4 py-2.5 text-[15px] whitespace-pre-wrap text-white">
          {text}
        </div>
      </div>
    );
  }

  const all: Citation[] = dataPart(message, "data-sources")?.citations ?? [];
  const citedSids = dataPart(message, "data-cited")?.sids;
  const verification = dataPart(message, "data-verification");
  const plan = dataPart(message, "data-plan");
  // While streaming, show sources as they get cited; afterwards, the server's verified list.
  const cited = citedSids ?? [...new Set([...text.matchAll(/\[S(\d+)\]/g)].map((m) => `S${m[1]}`))];
  const shown = all.filter((c) => cited.includes(c.sid));

  const showSource = (sid: string) => {
    setHighlighted(sid);
    document.getElementById(`src-${message.id}-${sid}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  const warn =
    verification && (verification.unverifiedNumbers.length > 0 || verification.unknownIds.length > 0 || verification.unsupported);

  return (
    <div className="flex gap-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-slate-900 text-xs font-bold text-white">
        AI
      </div>
      <div className="min-w-0 flex-1">
        {text ? <Markdown text={text} messageId={message.id} onCite={showSource} /> : null}

        {warn && !streaming && (
          <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
            <span className="font-semibold">⚠ Check before relying on this answer.</span>{" "}
            {verification.unverifiedNumbers.length > 0 && (
              <>
                These figures could not be found in the cited sources:{" "}
                <span className="font-medium tabular-nums">{verification.unverifiedNumbers.join(", ")}</span>.{" "}
              </>
            )}
            {verification.unknownIds.length > 0 && <>It refers to sources that were not provided ({verification.unknownIds.join(", ")}). </>}
            {verification.unsupported && <>The answer has no citations. </>}
          </div>
        )}
        {verification && !warn && !streaming && verification.checkedNumbers > 0 && (
          <div className="mt-2 text-xs text-emerald-700">✓ All {verification.checkedNumbers} figures were found in the cited sources.</div>
        )}

        <Sources messageId={message.id} citations={shown} highlighted={highlighted} />

        {plan && plan.subQueries.length > 0 && !streaming && (
          <details className="mt-3 text-xs text-slate-500">
            <summary className="cursor-pointer select-none hover:text-slate-700">How I searched</summary>
            <div className="mt-2 space-y-1 rounded-lg bg-slate-50 p-3">
              <div>
                <span className="font-medium text-slate-700">Question understood as:</span> {plan.standaloneQuestion}
              </div>
              {plan.subQueries.map((s, i) => (
                <div key={i}>
                  <span className="font-medium text-slate-700">Search {i + 1}:</span> “{s.query}”
                  {[
                    s.companies?.join(", "),
                    s.fiscalYears?.join(", "),
                    s.fileName,
                    s.statementTypes?.map((t) => FILTER_LABEL[t] ?? t).join(", "),
                    s.consolidated === null ? null : s.consolidated ? "consolidated" : "standalone",
                  ]
                    .filter(Boolean)
                    .map((f) => (
                      <span key={f} className="ml-1.5 rounded bg-white px-1.5 py-px ring-1 ring-slate-200">
                        {f}
                      </span>
                    ))}
                </div>
              ))}
              <div>
                {all.length} source passages retrieved, {shown.length} cited.
              </div>
            </div>
          </details>
        )}
      </div>
    </div>
  );
}
