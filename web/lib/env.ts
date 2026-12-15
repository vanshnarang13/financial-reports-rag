/**
 * Server-only configuration. Values come from `.env.local` locally and from
 * Vercel → Settings → Environment Variables in production. Never import this
 * from a client component: the OpenAI key must not reach the browser.
 */
import "server-only";

function required(name: string): string {
  const v = process.env[name]?.trim();
  if (!v) throw new Error(`Missing environment variable ${name}`);
  return v;
}

export const env = {
  openaiKey: () => required("OPENAI_API_KEY"),
  embedModel: () => process.env.OPENAI_EMBED_MODEL?.trim() || "text-embedding-3-small",
  chatModel: () => process.env.OPENAI_CHAT_MODEL?.trim() || "gpt-5.4-mini",
  routerModel: () => process.env.OPENAI_ROUTER_MODEL?.trim() || "gpt-5.4-mini",
  /** gpt-5 family only: "none" = no hidden reasoning (fastest; routing and grounded extraction don't need it). */
  reasoningEffort: () => process.env.OPENAI_REASONING_EFFORT?.trim() || "none",
  supabaseUrl: () => required("SUPABASE_URL").replace(/\/rest\/v1\/?$/, "").replace(/\/$/, ""),
  supabaseAnonKey: () => required("SUPABASE_ANON_KEY"),
};
