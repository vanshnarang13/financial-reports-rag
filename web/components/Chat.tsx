"use client";
/**
 * Chat screen: message list, progress line, example questions and composer.
 * Uses the AI SDK's useChat with the Python backend's /api/chat streaming endpoint.
 */
import { useChat } from "@ai-sdk/react";
import { DefaultChatTransport } from "ai";
import { useEffect, useRef, useState } from "react";
import type { ChatUIMessage } from "@/lib/types";
import { Message } from "./Message";

const EXAMPLES = [
  "What was Adani Green's consolidated net profit in FY24?",
  "Compare Adani Green's cash flow from operating activities in FY23 and FY24.",
  "From the scanned Q4 FY25 results, what was AGEL's total income for the quarter?",
  "What company is waree_FY24.pdf about?",
  "What was ReNew's total income in FY24?",
  "What was Waaree Energies' order book at the end of FY24?",
];

/** useChat surfaces non-200 responses as an Error whose message is the body. */
function friendlyError(e: Error): string {
  try {
    const j = JSON.parse(e.message);
    if (typeof j.error === "string") return j.error;
  } catch {
    /* not JSON */
  }
  return "Something went wrong. Please try again.";
}

/** Python (FastAPI) backend. Set at build time; locally http://localhost:8000. */
const MAX_HISTORY = 20; // messages sent per request
const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");

export function Chat() {
  const [input, setInput] = useState("");
  const [stage, setStage] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const { messages, sendMessage, status, stop, error, clearError, setMessages } = useChat<ChatUIMessage>({
    transport: new DefaultChatTransport({
      api: `${API_URL}/api/chat`,
      // Send only recent messages: the backend uses the last few turns for memory,
      // so long chats keep working and requests stay small.
      prepareSendMessagesRequest: ({ id, messages, body }) => ({
        body: { ...body, id, messages: messages.slice(-MAX_HISTORY) },
      }),
    }),
    onData: (part) => {
      if (part.type === "data-status") setStage(part.data.stage);
    },
    onFinish: () => setStage(null),
    onError: () => setStage(null),
  });
  const busy = status === "submitted" || status === "streaming";

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, stage]);

  const send = (text: string) => {
    const q = text.trim();
    if (!q || busy) return;
    clearError();
    setStage("Understanding the question");
    sendMessage({ text: q });
    setInput("");
  };

  return (
    <div className="flex min-h-dvh flex-col bg-slate-50">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-3xl items-center justify-between px-4 py-3">
          <div>
            <h1 className="text-base font-semibold text-slate-900">Financial Reports Assistant</h1>
            <p className="text-xs text-slate-500">
              Adani Green Energy FY18–FY25 · ReNew Energy Global FY22–FY24 · Waaree Energies FY23–FY24
            </p>
          </div>
          {messages.length > 0 && (
            <button
              onClick={() => {
                stop();
                setMessages([]);
                setStage(null);
                clearError();
              }}
              className="rounded-md px-2.5 py-1.5 text-xs font-medium text-slate-600 ring-1 ring-slate-200 hover:bg-slate-100"
            >
              New chat
            </button>
          )}
        </div>
      </header>

      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-6">
        {messages.length === 0 ? (
          <div className="mt-8">
            <h2 className="text-2xl font-semibold tracking-tight text-slate-900">Ask the annual reports</h2>
            <p className="mt-2 max-w-xl text-sm leading-relaxed text-slate-600">
              Answers come only from 14 indexed reports (text pages, tables and OCR of scanned pages). Every figure is cited to a
              page, and figures that can&apos;t be traced to a source are flagged.
            </p>
            <div className="mt-6 grid gap-2 sm:grid-cols-2">
              {EXAMPLES.map((q) => (
                <button
                  key={q}
                  onClick={() => send(q)}
                  className="rounded-xl border border-slate-200 bg-white p-3 text-left text-sm text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50/40"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="space-y-6">
            {messages.map((m, i) => (
              <Message key={m.id} message={m} streaming={busy && i === messages.length - 1} />
            ))}
            {busy && stage && (
              <div className="flex items-center gap-2 pl-10 text-sm text-slate-500">
                <span className="h-2 w-2 animate-pulse rounded-full bg-indigo-500" />
                {stage}…
              </div>
            )}
            {error && (
              <div className="ml-10 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">{friendlyError(error)}</div>
            )}
          </div>
        )}
        <div ref={bottomRef} />
      </main>

      <footer className="sticky bottom-0 border-t border-slate-200 bg-white">
        <form
          className="mx-auto flex max-w-3xl items-end gap-2 px-4 pt-3"
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
        >
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                send(input);
              }
            }}
            rows={1}
            maxLength={2000}
            placeholder="Ask about revenue, profit, cash flow, capacity…"
            aria-label="Your question"
            className="max-h-40 min-h-11 flex-1 resize-none rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-[15px] outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
          />
          {busy ? (
            <button type="button" onClick={stop} className="h-11 rounded-xl bg-slate-200 px-4 text-sm font-medium text-slate-800 hover:bg-slate-300">
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="h-11 rounded-xl bg-indigo-600 px-4 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-40"
            >
              Ask
            </button>
          )}
        </form>
        <p className="mx-auto max-w-3xl px-4 py-2 text-[11px] text-slate-400">
          Answers are generated from the documents and may contain errors. Verify figures against the cited pages. Not investment advice.
        </p>
      </footer>
    </div>
  );
}
