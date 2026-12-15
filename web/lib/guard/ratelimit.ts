/**
 * Per-IP rate limit (sliding window, in memory).
 * Good enough for a demo on Vercel: each warm instance keeps its own window, so
 * the effective limit is per instance. For a shared limit, swap in Upstash
 * Ratelimit (same interface). IPs are only held in memory, never stored.
 */
import "server-only";

const WINDOW_MS = 60_000;
const MAX_PER_WINDOW = Number(process.env.RATE_LIMIT_PER_MINUTE ?? 12);
const hits = new Map<string, number[]>();

export function rateLimit(ip: string): { ok: true } | { ok: false; retryAfterS: number } {
  const now = Date.now();
  const recent = (hits.get(ip) ?? []).filter((t) => now - t < WINDOW_MS);
  if (recent.length >= MAX_PER_WINDOW) {
    hits.set(ip, recent);
    return { ok: false, retryAfterS: Math.ceil((WINDOW_MS - (now - recent[0])) / 1000) };
  }
  recent.push(now);
  hits.set(ip, recent);
  if (hits.size > 5000) for (const [k, v] of hits) if (now - v[v.length - 1] > WINDOW_MS) hits.delete(k);
  return { ok: true };
}

export function clientIp(req: Request): string {
  return req.headers.get("x-forwarded-for")?.split(",")[0].trim() || req.headers.get("x-real-ip") || "local";
}
