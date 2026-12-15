/**
 * Safety moderation of the user's message with OpenAI's free moderation
 * endpoint (omni-moderation-latest). Fails open with a log line: an outage of
 * the moderation API should not take the whole chatbot down, and every answer
 * is still restricted to the reports by the grounded prompt.
 */
import "server-only";
import { env } from "../env";

export async function moderate(text: string): Promise<{ flagged: boolean; categories: string[] }> {
  try {
    const res = await fetch("https://api.openai.com/v1/moderations", {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${env.openaiKey()}` },
      body: JSON.stringify({ model: "omni-moderation-latest", input: text }),
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) throw new Error(`moderation HTTP ${res.status}`);
    const r = (await res.json()).results?.[0];
    const categories = Object.entries(r?.categories ?? {})
      .filter(([, v]) => v)
      .map(([k]) => k);
    return { flagged: Boolean(r?.flagged), categories };
  } catch (e) {
    console.warn("moderation unavailable, continuing:", (e as Error).message);
    return { flagged: false, categories: [] };
  }
}
