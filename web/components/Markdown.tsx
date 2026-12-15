"use client";
/**
 * Renders an answer as Markdown (GFM tables) and turns [S#] markers into
 * citation chips that jump to the matching source card.
 */
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const CITE = /\[S(\d+)\](?!\()/g;

export function Markdown({ text, messageId, onCite }: { text: string; messageId: string; onCite?: (sid: string) => void }) {
  // [S3] → [S3](#cite-<msg>-S3) so the link renderer below can style it as a chip.
  const md = text.replace(CITE, (_m, n) => `[S${n}](#cite-${messageId}-S${n})`);
  return (
    <div className="answer text-[15px] leading-relaxed text-slate-800">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => {
            const m = href?.match(/^#cite-.+-(S\d+)$/);
            if (m) {
              return (
                <a
                  href={href}
                  onClick={(e) => {
                    e.preventDefault();
                    onCite?.(m[1]);
                  }}
                  className="mx-0.5 inline-flex -translate-y-px items-center rounded-md bg-indigo-50 px-1.5 py-px align-baseline text-[11px] font-semibold text-indigo-700 ring-1 ring-indigo-200 transition hover:bg-indigo-100"
                  title={`Show source ${m[1]}`}
                >
                  {m[1]}
                </a>
              );
            }
            return (
              <a href={href} target="_blank" rel="noreferrer" className="text-indigo-700 underline">
                {children}
              </a>
            );
          },
          table: ({ children }) => (
            <div className="my-3 overflow-x-auto rounded-lg ring-1 ring-slate-200">
              <table className="w-full border-collapse text-sm">{children}</table>
            </div>
          ),
          th: ({ children }) => <th className="bg-slate-50 px-3 py-2 text-left font-semibold text-slate-700">{children}</th>,
          td: ({ children }) => <td className="border-t border-slate-100 px-3 py-2 tabular-nums">{children}</td>,
          p: ({ children }) => <p className="my-2">{children}</p>,
          ul: ({ children }) => <ul className="my-2 list-disc space-y-1 pl-5">{children}</ul>,
          ol: ({ children }) => <ol className="my-2 list-decimal space-y-1 pl-5">{children}</ol>,
          strong: ({ children }) => <strong className="font-semibold text-slate-900">{children}</strong>,
          code: ({ children }) => <code className="rounded bg-slate-100 px-1 py-0.5 text-[13px]">{children}</code>,
        }}
      >
        {md}
      </ReactMarkdown>
    </div>
  );
}
