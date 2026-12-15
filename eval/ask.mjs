// Usage: node eval/ask.mjs "question" ["follow-up" ...]   (ENDPOINT env, default http://localhost:3005/api/chat)
// Sends each question in turn (keeping history), prints answer, plan, cited sources and latency.
const endpoint = process.env.ENDPOINT ?? "http://localhost:3005/api/chat";
const messages = [];
for (const q of process.argv.slice(2)) {
  messages.push({ id: crypto.randomUUID(), role: "user", parts: [{ type: "text", text: q }] });
  const t0 = Date.now();
  const res = await fetch(endpoint, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ messages }) });
  if (!res.ok) { console.log(res.status, await res.text()); process.exit(1); }
  let text = "", plan, sources = [], cited = [], firstToken = 0, verification, guard;
  const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
  for (;;) {
    const { value, done } = await reader.read(); if (done) break;
    buf += dec.decode(value, { stream: true });
    let i; while ((i = buf.indexOf("\n\n")) >= 0) {
      const ev = buf.slice(0, i); buf = buf.slice(i + 2);
      const line = ev.split("\n").find((l) => l.startsWith("data: ")); if (!line || line === "data: [DONE]") continue;
      const c = JSON.parse(line.slice(6));
      if (c.type === "text-delta") { if (!firstToken) firstToken = Date.now() - t0; text += c.delta; }
      else if (c.type === "data-plan") plan = c.data;
      else if (c.type === "data-sources") sources = c.data.citations;
      else if (c.type === "data-cited") cited = c.data.sids;
      else if (c.type === "data-verification") verification = c.data;
      else if (c.type === "data-guard") guard = c.data.reason;
      else if (c.type === "error") text += `\n[ERROR] ${c.errorText}`;
    }
  }
  messages.push({ id: crypto.randomUUID(), role: "assistant", parts: [{ type: "text", text }] });
  console.log(`\n### Q: ${q}`);
  if (plan) console.log(`plan: intent=${plan.intent} | "${plan.standaloneQuestion}"\n  ` + plan.subQueries.map((s) => `{${s.query} | co=${s.companies} fy=${s.fiscalYears} file=${s.fileName} st=${s.statementTypes} cons=${s.consolidated}}`).join("\n  "));
  console.log(`--- answer (first token ${firstToken}ms, total ${Date.now() - t0}ms)\n${text}`);
  if (guard) console.log(`--- guard: ${guard}`);
  if (verification) console.log(`--- verification: checked ${verification.checkedNumbers} figures; unverified=${JSON.stringify(verification.unverifiedNumbers)} unknownIds=${JSON.stringify(verification.unknownIds)} unsupported=${verification.unsupported}`);
  console.log("--- cited: " + sources.filter((s) => cited.includes(s.sid)).map((s) => `${s.sid} ${s.fileName} p.${s.page}${s.kind === "table" ? " table" : ""}${s.documentType === "ocr" ? " (OCR)" : ""}`).join("; "));
}
